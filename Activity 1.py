import numpy as np
import cv2
import pyautogui
import time

cap= cv2.VideoCapture(1)

SCROLL_SPEED= 300
last_scroll= 0

lower= np.array([0, 20, 70])
upper= np.array([20, 255, 255])

prev_time= 0

while True:
    ret, frame= cap.read()
    if not ret:
        break

    frame= cv2.flip(frame, 1)

    curr_time= time.time()
    fps= 1 / (curr_time - prev_time) 
    prev_time= curr_time

    hsv= cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask= cv2.inRange(hsv, lower, upper)

    mask= cv2.GaussianBlur(mask, (5, 5), 0)

    contours, _= cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    gesture= 'None'

    if contours:
        cnt= max(contours, key=cv2.contourArea)
        area= cv2.contourArea(cnt)

        cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)

        if area > 20000:
            gesture= 'Open_hand'

        elif area > 8000:
            gesture= 'Fist'

    if time.time() - last_scroll > 1:
        if gesture == 'Open_hand':
            pyautogui.scroll(SCROLL_SPEED)
    
        elif gesture == 'Fist':
            pyautogui.scroll(-SCROLL_SPEED)
            
    cv2.putText(frame, f'Gesture: {gesture}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f'FPS: {int(fps)}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Frame', frame)
    cv2.imshow('Mask', mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()