import carla
import time
import random
import pygame
import math
import cv2
import numpy as np
import queue


def process_control(vehicle, event, control):
    control.throttle = 0
    control.steer = 0
    control.brake = 0

    v_vec = vehicle.get_velocity()
    v_speed = math.fabs(math.sqrt(v_vec.x**2 + v_vec.y**2 + v_vec.z**2))
    
    is_stat = v_speed < 0.01

    done = False

    if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_UP:
            print("KEYDOWN K_UP")
            control.reverse = False
            control.throttle = 1     
        elif event.key == pygame.K_DOWN:
            print("KEYDOWN K_DOWN")
            control.brake = 0.5
            if is_stat:
                control.brake = 0
                control.reverse = True
                control.throttle = 0.5
                control.gear = 1
            
        elif event.key == pygame.K_LEFT:
            print("KEYDOWN K_LEFT")
            control.steer = -1
        elif event.key == pygame.K_RIGHT:
            print("KEYDOWN K_RIGHT")
            control.steer = 1
        elif event.key == pygame.K_SPACE:
            print("quit game")
            pygame.quit()
            done = True
    #unpressed
    elif event.type == pygame.KEYUP:
        print("KEYUP")
        control.throttle = 0
        control.steer = 0
        control.brake = 0
        
    vehicle.apply_control(control)
    return done


camera_surface = None  # global image buffer

def process_image(image):
    global camera_surface
    # Convert raw BGRA to RGB array
    img_array = np.frombuffer(image.raw_data, dtype=np.uint8)
    img_array = img_array.reshape((image.height, image.width, 4))[:, :, :3]  # Drop alpha
    img_array = img_array[:, :, ::-1]  # Convert BGR to RGB

    # Convert to pygame surface
    camera_surface = pygame.surfarray.make_surface(img_array.swapaxes(0, 1))

def cv_display(image):
    i = np.array(image.raw_data)
    i2 = i.reshape((600, 800, 4))
    i3 = i2[:,:,:3]
    cv2.imshow("", i3)
    cv2.waitKey(1)

    return i3/255.0

class CarEnv:
    sensor_list = []
    npc_car_list = []
    is_sync = False
    is_game_mode = False

    def __init__(self):
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(5.0)
        self.world = self.client.get_world()
        self.world_bp = self.world.get_blueprint_library()

        self.spawn_points = self.world.get_map().get_spawn_points()
        self.spectator = self.world.get_spectator()
        
        # self.spawn_car()
        
    def spawn_car(self, sp=None):
        self.vehicle_bps = self.world_bp.filter('vehicle.*.*')
        self.vehicle_bp = self.vehicle_bps[0]
        self.vehicle_bp.set_attribute('role_name', 'hero')
        self.cam_bp = self.world_bp.find('sensor.camera.rgb')
        self.cam_bp.set_attribute('image_size_x', '800')
        self.cam_bp.set_attribute('image_size_y', '600')
        self.cam_bp.set_attribute('fov', '110')

        self.image_queue = queue.Queue()

        if not sp:
            self.car_sp = random.choice(self.spawn_points)

        self.is_game_mode = int(input('is game mode? input 0 or 1'))


        self.car = self.world.spawn_actor(self.vehicle_bp, self.car_sp)
        print(f'spawned {self.car.id}')
        cam_transform = carla.Transform(carla.Location(x=-4, z=3), carla.Rotation(pitch=-15))
        self.rgb_cam = self.world.spawn_actor(self.cam_bp, cam_transform, attach_to=self.car)

        if self.is_game_mode:
            self.rgb_cam.listen(process_image)
        else:
            self.rgb_cam.listen(lambda img: self.image_queue.put(img))
        self.sensor_list.append(self.rgb_cam)

        # move spectator to spawn point
        backward_offset = -3.0
        spec_trans = self.car_sp.location + self.car_sp.get_forward_vector() * backward_offset

        spec_trans.z += 2.0
        camera_rotation = carla.Rotation(
            pitch=-15.0,  # downward tilt
            yaw=self.car_sp.rotation.yaw,
            roll=0.0
        )

        self.spectator.set_transform(carla.Transform(spec_trans, camera_rotation))
        

    def display_rgb(self):
        try:
            image = self.image_queue.get(block=False)
            cv_display(image=image)
        except queue.Empty:
            print('empty')

    def set_sync(self):
        settings = self.world.get_settings()
        settings.synchronous_mode = True  # Enables synchronous mode
        settings.fixed_delta_seconds = 0.05  # Optional: fixed simulation step (e.g., 20 FPS)
        self.world.apply_settings(settings)
        self.is_sync = True

    def is_at_traffic_light(self):
        is_at = self.car.is_at_traffic_light()
        if is_at:
            print(f'is at traffic light: {is_at}')
            print(f'light: {self.car.get_traffic_light_state()}')

    def create_tm(self):
        self.TM_PORT = 8000
        self.tm = self.client.get_trafficmanager(self.TM_PORT)
        self.tm.set_hybrid_physics_mode(True)

    def spawn_NPC_cars(self):
        for i in range(50):
            c = self.world.try_spawn_actor(random.choice(self.vehicle_bps), random.choice(self.spawn_points))
            if c is not None:
                c.set_autopilot(True, self.TM_PORT)
                self.npc_car_list.append(c)
                print(f'spawned {c.id}')

    def draw_traffic_lights(self):
        self.traffic_lights = self.world.get_actors().filter('traffic.traffic_light')

        for i,tl in enumerate(self.traffic_lights):
            loc = tl.get_transform().location
            
            self.world.debug.draw_string(
                loc,
                text=str(tl.id),
                color=carla.Color(r=255, g=0, b=0),
                life_time=1000.0,
                persistent_lines=True
            )

    def change_traffic_light(self, id):
        tl = self.world.get_actors().find(id)
        tl.freeze(True) #prevent automatic update
        tl.set_state(carla.TrafficLightState.Yellow)
        print(f'turning {id} from {tl.get_state()} to y')

    def draw_waypoints(self, waypoints):
        for w in waypoints:
            self.world.debug.draw_string(
                w.transform.location,
                str(w.road_id),
                False,
                carla.Color(r=255, g=0, b=0),
                60.0,
                True
            )

    def create_route(self):
        waypoints = []
        self.wps = self.world.get_map().generate_waypoints(distance=5.0)

        
        start = self.wps[0]
        print(start)
        
        waypoints = [start] + start.next_until_lane_end(2.0)
        
        route_ind = [36, 37, 32, 23, 128, 70, 130, 124]
        route = []
        for ind in route_ind:
            route.append(self.spawn_points[ind].location)
        # self.spectator.set_transform(self.spawn_points[route_ind[0]])

        self.spawn_car(self.spawn_points[route_ind[0]])
        self.car.set_autopilot(True, self.TM_PORT)
        self.tm.set_path(self.car, route)

        for i,s in enumerate(self.spawn_points):
            self.world.debug.draw_string(
                s.location,
                text=str(i),
                color=carla.Color(r=255, g=0, b=0),
                life_time=1000.0,
                persistent_lines=True
            )
    def spawn_walker(self, spawn_point=None):
        try:
            walker_bps = self.world_bp.filter('walker.pedestrian.*')
            bp = random.choice(walker_bps)
            sp = spawn_point if spawn_point else random.choice(self.spawn_points)
            self.walker = self.world.spawn_actor(bp, sp)

            # ai_walker_bp = self.world_bp.find('controller.ai.walker')
            # self.ai_walker_controller = self.world.spawn_actor(ai_walker_bp, carla.Transform(), attach_to=self.walker)

            # print(f'spawn walker {self.walker} at {sp.location} and controller {self.ai_walker_controller}')
            # print(f'waler state {self.walker.get_state()} {self.ai_walker_controller.get_state()}')
            # self.ai_walker_controller.start()
            # self.ai_walker_controller.set_max_speed(1 + random.random())
            # loc = sp.location + carla.Location(x=2)
            # print(f'loc: {loc}')
            # self.ai_walker_controller.go_to_location(loc)

            control = carla.WalkerControl()
            control.direction = carla.Vector3D(x=1.0, y=0.0, z=0.0)  # Move along +X
            control.speed = 5
            self.walker.apply_control(control)
        except Exception as e:
            print(f'fail to spawn walker: {e}')

    def cleanup(self):
        try:
            actors = self.world.get_actors()
            for a in actors:
                type_id = a.type_id

                if type_id.startswith('sensor.') or type_id.startswith('controller.ai'):
                    a.stop()

                if type_id.startswith('sensor.') or type_id.startswith('vehicle.') or type_id.startswith('walker.'):
                    print(f'destroy {type_id} with id {a.id}')
                    a.destroy()
        
            if self.npc_car_list:
                self.client.apply_batch([carla.command.DestroyActor(x) for x in self.npc_car_list])
            
            if self.is_sync:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)

            if self.is_game_mode:
                cv2.destroyAllWindows()

        except Exception as e:
            print(f'fail to clean up: {e}')



def init():
    env = CarEnv()
    env.cleanup()
    try:
        # env.set_sync()
        # env.create_tm()
        # env.spawn_NPC_cars()
        # env.draw_traffic_lights()
        # env.create_route()

        env.spawn_walker(env.spectator.get_transform())

        # contorl = carla.VehicleControl()
        # pygame.init()
        # display = pygame.display.set_mode((800, 600))

        # crashed = False
        # done = False
        # while not crashed:
        #     for e in pygame.event.get():
        #         done = process_control(vehicle=env.car, event=e, control=contorl)
        #         if done:
        #             return
                
        #     if camera_surface:
        #         display.blit(camera_surface, (0,0))
            
        #     pygame.display.flip()
        #     env.is_at_traffic_light()
        #     env.world.tick()

        # pygame.quit()
        # print('end')

        # while True:
        #     env.world.tick()
        #     env.display_rgb()
        time.sleep(10)
        
        
    except KeyboardInterrupt:
        pass
    finally:
        env.cleanup()

init()

