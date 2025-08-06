import carla
import random
import time
import numpy as np
import cv2
import queue
import math
import gymnasium as gym
from gymnasium import spaces

print('hello')


SECONDS_PER_EPISODE = 10

IMG_X = 160
IMG_Y = 120


def process_img(image):
    i = np.array(image.raw_data)
    i2 = i.reshape((IMG_Y, IMG_X, 4))
    i3 = i2[:,:,:3]

    return i3

def cv_display(i3):
    cv2.imshow("", i3)
    cv2.waitKey(1)

    return i3/255


class CarEnv(gym.Env):
    collision_data = []
    sensor_list = []
    lane_invasion_data = []

    def __init__(self):
        super().__init__()

        # Connect to CARLA
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        self.world_bp = self.world.get_blueprint_library()
        self.spawn_points = self.world.get_map().get_spawn_points()
        self.spectator = self.world.get_spectator()


        settings = self.world.get_settings()
        settings.synchronous_mode = True  # Enables synchronous mode
        settings.fixed_delta_seconds = 0.05  # Optional: fixed simulation step (e.g., 20 FPS)
        self.world.apply_settings(settings)

        self.vehicle_bp = self.world_bp.filter('vehicle.*.*')[0]
        self.cam_bp = self.world_bp.find('sensor.camera.rgb')
        self.cam_bp.set_attribute('image_size_x', str(IMG_X))
        self.cam_bp.set_attribute('image_size_y', str(IMG_Y))
        self.cam_bp.set_attribute('fov', '110')
        self.colsen_bp = self.world_bp.find('sensor.other.collision')
        self.lane_sensor_bp = self.world_bp.find('sensor.other.lane_invasion')

        self._cleanup()

        self.vehicle = None
        self.rgb_cam = None
        self.colsen = None
        self.image_queue = queue.Queue()
      
        self.observation_space = spaces.Dict({
            "image": spaces.Box(low=0, high=1, shape=(3, IMG_Y, IMG_X), dtype=np.float32),
            "velocity": spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),  # vx, vy
            "lane_invasion": spaces.Discrete(2) 
        })

        # Normalized continuous action space: steer [-1,1], throttle [0,1], brake [0,1]
        self.action_space = spaces.Box(low=np.array([-1.0, 0.0, 0.0]), high=np.array([1.0, 1.0, 1.0]), dtype=np.float64)

    def _get_obs(self):
        try:
            # Get image
            # image = self.image_queue.get(timeout=2.0)
            image = self.image_queue.get(timeout=1.0)

            img = process_img(image)  # shape: (600, 800, 3), float32 in [0, 1]
            # cv_display(img)
            img = np.transpose(img, (2, 0, 1))  # to (3, 600, 800)

            # Get velocity
            velocity = self.vehicle.get_velocity()
            vx = np.clip(velocity.x / 50.0, -1.0, 1.0)
            vy = np.clip(velocity.y / 50.0, -1.0, 1.0)

            lane_invaded = int(len(self.lane_invasion_data) > 0)

            obs = {
                "image": img.astype(np.float32) / 255.0,
                "velocity": np.array([vx, vy], dtype=np.float32),
                "lane_invasion": lane_invaded
            }

            return obs

        except queue.Empty:
            print('empty queue')
            return {
                "image": np.zeros((3, IMG_Y, IMG_X), dtype=np.float32),
                "velocity": np.zeros((2,), dtype=np.float32),
                "lane_invasion": 0
            }

    def _clear_image_queue(self):
        while not self.image_queue.empty():
            try:
                self.image_queue.get_nowait()
            except queue.Empty:
                break

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._cleanup()
        self.collision_data.clear()
        self.lane_invasion_data.clear()
        self._clear_image_queue()

        # Vehicle
        # spawn_point = random.choice(self.spawn_points)
        for s in self.spawn_points:
            self.vehicle = self.world.try_spawn_actor(self.vehicle_bp, s)
            if self.vehicle:
                self.spawn_point = s
                break

        backward_offset = -3.0
        spec_trans = self.spawn_point.location + self.spawn_point.get_forward_vector() * backward_offset

        spec_trans.z += 2.0
        camera_rotation = carla.Rotation(
            pitch=-15.0,  # downward tilt
            yaw=self.spawn_point.rotation.yaw,
            roll=0.0
        )

        self.spectator.set_transform(carla.Transform(spec_trans, camera_rotation))

        # RGB camera
        cam_transform = carla.Transform(carla.Location(x=-4, z=3), carla.Rotation(pitch=-15))
        self.rgb_cam = self.world.spawn_actor(self.cam_bp, cam_transform, attach_to=self.vehicle)
        self.rgb_cam.listen(lambda image: self.image_queue.put(image))
        self.sensor_list.append(self.rgb_cam)

        # Collision sensor
        self.colsen = self.world.spawn_actor(self.colsen_bp, carla.Transform(), attach_to=self.vehicle)
        self.colsen.listen(lambda event: self.collision_data.append(event))
        self.sensor_list.append(self.colsen)

        # lane invasion
        self.lane_sensor = self.world.spawn_actor(self.lane_sensor_bp, carla.Transform(), attach_to=self.vehicle)
        self.lane_sensor.listen(lambda event: self.lane_invasion_data.append(event))
        self.sensor_list.append(self.lane_sensor)

        self.step_count = 0

        self.vehicle.apply_control(carla.VehicleControl(throttle=1, steer=0, brake=0))

        time.sleep(4.0)
        return self._get_obs(), {}

    def step(self, action):
        # print(f'step count {self.step_count}')
        self.step_count += 1
        steer = float(action[0])
        throttle = float(action[1])
        brake = float(action[2])

        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        self.vehicle.apply_control(control)

        self.world.tick()

        v = self.vehicle.get_velocity()
        speed = math.sqrt(v.x**2 + v.y**2 + v.z**2) * 3.6

        done = False
        reward = 0

        # Primary Reward for Driving
        # Reward the agent for speed, but penalize it for being too slow.
        # This function provides a continuous reward signal that encourages a moderate pace.
        if speed > 1.0: # Reward for a non-zero speed
            reward = speed * 0.1 # A small, positive reward for every km/h
        else: # Small penalty for being very slow
            reward = -5.0

        # Penalty for Braking
        # Discourage braking, but don't over-penalize it.
        reward -= brake * 1.0

        # Penalty for Steering
        # Discourage excessive steering.
        reward -= abs(steer) * 0.5

        # Penalty for Collisions
        if self.collision_data:
            reward = -200.0
            done = True

        if self.lane_invasion_data:
            reward = -150.0
            done = True
        
        # End episode after a certain number of steps
        if self.step_count >= 1000:
            reward += 10.0 # small bonus for finishing an episode
            done = True

        obs = self._get_obs()
        # print(f'step {self.step_count} obs: {obs}')

        return obs, reward, done, False, {}
        

    def close(self):
        self._cleanup()
        settings = self.world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        self.world.apply_settings(settings)
        print(f'cleaned up')


    def _cleanup(self):
        for a in self.world.get_actors().filter('vehicle.*.*'):
            a.destroy()

        for s in self.sensor_list:
            try:
                if s.is_listening():
                    s.stop()
                s.destroy()
            except:
                pass
        self.sensor_list = []


# env = CarEnv()
#        #draw route
# debug = env.world.debug
# for i, sp in enumerate(env.spawn_points):
#     debug.draw_string(sp.location, str(i), life_time=10)

# time.sleep(10)