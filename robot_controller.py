##########################################################################
# Main Robot Controller for ND Robotics Course
# 5-8-2026
# Professor McLaughlin
##########################################################################
import os
import pygame
import time
from sabertooth import Sabertooth
from ps5_controller import PS5_Controller

# Station 2 ambient sound (Week 9, Final Requirements 5.6): a random robot sound every
# 1-5 s while driving. Triangle pauses/restarts it; D-pad up/down changes the volume.
AMBIENT_VOLUME = 0.6

def soften(value, limit=127):
    # Squared stick response: half stick gives a quarter of full speed, so small
    # pushes are gentle, while full stick still reaches full speed.
    scaled = value / limit
    return round(limit * scaled * abs(scaled))

def move_robot(saber, control_request):
    # Sends motor commands to the Sabertooth motor controller.
    speed = -soften(control_request["reqLeftJoyYValue"])
    turn = -soften(control_request["reqLeftJoyXValue"])
    saber.drive(speed, turn)

def main():
    sound = None
    try:
        # Initialize the PS5 Controller class
        ps5 = PS5_Controller()
        ps5.initialize_controller()

        # Initialize Sabertooth motor controller
        saber = Sabertooth()
        saber.set_ramping(8)  # Fast Ramping 1-10, Slow 11-20, Intermediate 21-80
        isMoving = False

        # Ambient sound: never blocks; ambient.update() only checks the clock.
        ambient = None
        try:
            from usb_sound_controller import USB_SoundController
            from ambient import AmbientSound
            sound = USB_SoundController(volume=AMBIENT_VOLUME)
            ambient = AmbientSound(sound)
            print(f"Ambient sound ON ({len(ambient.files)} sounds). Triangle: pause/restart. D-pad up/down: volume.")
            print("  " + ", ".join(os.path.basename(f) for f in ambient.files))
        except Exception as exc:
            print(f"WARNING: ambient sound unavailable ({exc}). Driving still works.")

        ps5_last_check_time = time.time()
        ps5_loop_interval = 0.02  # 20ms interval
        
        motor_controller_last_check_time = time.time()
        motor_controller_loop_interval = 0.04  # 40ms interval

        while True:
            current_time = time.time()

            # Check PS5 controller state
            if current_time - ps5_last_check_time >= ps5_loop_interval:
                pygame.event.pump()
                ps5.check_controls()
                ps5_last_check_time = current_time

            if ambient is not None:
                if ps5.control_request["reqTriangle"]:
                    print("Ambient sound", "ON" if ambient.toggle(current_time) else "OFF")
                if ps5.control_request["reqArrowUp"] or ps5.control_request["reqArrowDown"]:
                    step = 0.1 if ps5.control_request["reqArrowUp"] else -0.1
                    volume = round(max(0.0, min(1.0, sound.volume + step)), 1)
                    sound.set_volume(volume)
                    sound.volume = volume          # so the next press steps from here
                    print(f"Volume {volume:.1f}")
                played = ambient.update(current_time)
                if played:
                    print(f"  ambient: {os.path.basename(played)}")

            # Move the robot if left joystick is moved
            if ps5.control_request["reqLeftJoyMade"]:
                if current_time - motor_controller_last_check_time >= motor_controller_loop_interval:
                    move_robot(saber, ps5.control_request)
                    isMoving = True
                    motor_controller_last_check_time = time.time()
            else:
                if isMoving:
                    isMoving = False
                    saber.stop()

            # Reset PS5 request variables for next loop
            if ps5.control_request["reqMade"]:
                ps5.reset_controller_state()
                
            # Provide a brief sleep to allow worker threads to catch up to main loop
            time.sleep(.001)

    except KeyboardInterrupt:
        print("Exiting program...")

    finally:
        if sound is not None:
            sound.stop_sound()
            sound.close()
        pygame.joystick.quit()
        pygame.quit()
        saber.close()
        print("PS5 controller disconnected.")

if __name__ == "__main__":
    main()
