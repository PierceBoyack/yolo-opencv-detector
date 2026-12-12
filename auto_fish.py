import numpy as np
import win32gui, win32ui, win32con, win32api
from PIL import Image
from time import sleep, time
from pynput.keyboard import Key, Controller
import keyboard
import cv2 as cv
import os
import sys
import ctypes
import random

class ChromeCapture:
  w = 0
  h = 0
  hwnd = None
  title = None
  cropped_x = 0
  cropped_y = 0

  def find_chrome_windows(self):
    chrome_hwnds = []
    def enum_callback(hwnd, _):
      # Check if the window is visible
      if win32gui.IsWindowVisible(hwnd):
        class_name = win32gui.GetClassName(hwnd)
        title = win32gui.GetWindowText(hwnd)

        # Match Chrome's class name and the standard title suffix
        if class_name == "Chrome_WidgetWin_1" and title.endswith("lofi.town - Google Chrome"):
          chrome_hwnds.append((hwnd, title))

    win32gui.EnumWindows(enum_callback, None)
    return chrome_hwnds

  def __init__(self):
    # Tell Windows to return real physical pixel dimensions
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    windows = self.find_chrome_windows()
    if (not windows):
      raise Exception("found no chrome window")
    for hwnd, title in windows:
      print(f"Found Chrome Window: {hwnd} -> '{title}'")
    print(f"Defaulting to {windows[0]}")
    self.hwnd, self.title = windows[0]
    window_rect = win32gui.GetWindowRect(self.hwnd)
    self.w = window_rect[2] - window_rect[0]
    self.h = window_rect[3] - window_rect[1]    

  def get_screenshot(self):
    # Get full window dimensions for PrintWindow
    left, top, right, bottom = win32gui.GetWindowRect(self.hwnd)
    full_w = right - left
    full_h = bottom - top

    wDC = win32gui.GetWindowDC(self.hwnd)
    dcObj = win32ui.CreateDCFromHandle(wDC)
    cDC = dcObj.CreateCompatibleDC()
    dataBitMap = win32ui.CreateBitmap()
    dataBitMap.CreateCompatibleBitmap(dcObj, full_w, full_h)
    cDC.SelectObject(dataBitMap)

    # Flag 2 = PW_RENDERFULLCONTENT (captures Chrome/DirectComposition)
    # Flag 3 = PW_CLIENTONLY | PW_RENDERFULLCONTENT
    ctypes.windll.user32.PrintWindow(self.hwnd, cDC.GetSafeHdc(), 2)

    signedIntsArray = dataBitMap.GetBitmapBits(True)
    img = np.frombuffer(signedIntsArray, dtype=np.uint8).reshape(full_h, full_w, 4)

    dcObj.DeleteDC()
    cDC.DeleteDC()
    win32gui.ReleaseDC(self.hwnd, wDC)
    win32gui.DeleteObject(dataBitMap.GetHandle())

    # Drop alpha (BGRA -> BGR) and reverse channels to RGB
    img = img[self.cropped_y : self.cropped_y + self.h, self.cropped_x : self.cropped_x + self.w, :3][..., ::-1]
    img = np.ascontiguousarray(img)
        
    return img

  def generate_image_dataset(self):
    if not os.path.exists("images"):
      os.mkdir("images")
    while(True):
      img = self.get_screenshot()
      im = Image.fromarray(img)
      im.save(f"./images/img_{len(os.listdir('images'))}.jpg")
      sleep(0.3)

  def resetFileNames(self):
    acc = 0
    for filename in os.listdir("images"):
      old_file_path = os.path.join("images", filename)
      newName = f"image_{acc}.jpg"
      newPath = os.path.join("images", newName)
      if not os.path.exists(newPath):
        os.rename(old_file_path, newPath)
        acc += 1
      
  def get_window_size(self):
    return (self.w, self.h)

class ImageProcessor:
  W = 0
  H = 0
  net = None
  ln = None
  classes = {}
  colors = []

  def __init__(self, img_size, cfg_file, weights_file):
    np.random.seed(42)
    self.net = cv.dnn.readNetFromDarknet(cfg_file, weights_file)
    self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    self.ln = self.net.getLayerNames()
    self.ln = [self.ln[i-1] for i in self.net.getUnconnectedOutLayers()]
    self.W = img_size[0]
    self.H = img_size[1]
    
    with open('yolov4-tiny/obj.names', 'r') as file:
      lines = file.readlines()
    for i, line in enumerate(lines):
      self.classes[i] = line.strip()
        
    # If you plan to utilize more than six classes, please include additional colors in this list.
    self.colors = [
      (0, 255, 0), 
      (0, 0, 255), 
      (255, 0, 0), 
      (255, 255, 0), 
      (255, 0, 255), 
      (0, 255, 255)
    ]
        

  def proccess_image(self, img):

    blob = cv.dnn.blobFromImage(img, 1/255.0, (416, 416), swapRB=True, crop=False)
    self.net.setInput(blob)
    outputs = self.net.forward(self.ln)
    outputs = np.vstack(outputs)
    
    coordinates = self.get_coordinates(outputs, 0.5)

    self.draw_identified_objects(img, coordinates)

    return coordinates

  def get_coordinates(self, outputs, conf):
    boxes = []
    confidences = []
    classIDs = []

    for output in outputs:
      scores = output[5:]
      
      classID = np.argmax(scores)
      confidence = scores[classID]
      if confidence > conf:
        x, y, w, h = output[:4] * np.array([self.W, self.H, self.W, self.H])
        p0 = int(x - w//2), int(y - h//2)
        boxes.append([*p0, int(w), int(h)])
        confidences.append(float(confidence))
        classIDs.append(classID)

    indices = cv.dnn.NMSBoxes(boxes, confidences, conf, conf-0.1)

    if len(indices) == 0:
      return []

    coordinates = []
    for i in indices.flatten():
      (x, y) = (boxes[i][0], boxes[i][1])
      (w, h) = (boxes[i][2], boxes[i][3])

      coordinates.append({'x': x, 'y': y, 'w': w, 'h': h, 'class': classIDs[i], 'class_name': self.classes[classIDs[i]]})
    return coordinates

  def draw_identified_objects(self, img, coordinates):
    img = cv.cvtColor(img, cv.COLOR_RGB2BGR)
    for coordinate in coordinates:
      x = coordinate['x']
      y = coordinate['y']
      w = coordinate['w']
      h = coordinate['h']
      classID = coordinate['class']
      
      color = self.colors[classID]
      
      cv.rectangle(img, (x, y), (x + w, y + h), color, 2)
      cv.putText(img, self.classes[classID], (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv.imshow('DETECTED OBJECTS',  img)

def send_background_space(hwnd):
  scan_code = win32api.MapVirtualKey(win32con.VK_SPACE, 0)
  lparam_down = 1 | (scan_code << 16)
  lparam_up = 1 | (scan_code << 16) | (1 << 30) | (1 << 31)

  win32api.PostMessage(hwnd, win32con.WM_KEYDOWN, win32con.VK_SPACE, lparam_down)
  sleep(0.05)
  win32api.PostMessage(hwnd, win32con.WM_KEYUP, win32con.VK_SPACE, lparam_up)


sleep(4)

cfg_file_name = "./yolov4-tiny/yolov4-tiny-custom.cfg"
weights_file_name = "yolov4-tiny-custom_last.weights"

chromeCap = ChromeCapture()
improc = ImageProcessor(chromeCap.get_window_size(), cfg_file_name, weights_file_name)
pynputKeyboard = Controller()

while(True):
    
  ss = chromeCap.get_screenshot()
  coordinates = improc.proccess_image(ss)
  if (coordinates == []):
    send_background_space(chromeCap.hwnd)
    sleep(1)
    continue

  if cv.waitKey(1) == ord('q'):
    cv.destroyAllWindows()
    break
  
  if keyboard.is_pressed("q"):
    cv.destroyAllWindows()
    sys.exit()
    break

  for c in coordinates:
    if (c["class_name"] == "cast" or c["class_name"] == "reel" or c["class_name"] == "hit"):
      win32api.PostMessage(chromeCap.hwnd, win32con.WM_KEYDOWN, win32con.VK_SPACE, 0)
      sleep(0.05)
      win32api.PostMessage(chromeCap.hwnd, win32con.WM_KEYUP, win32con.VK_SPACE, 0)
      sleep(0.3)
