import cv2
import os

def detect_face_boxes(net, frame, conf_threshold=0.5):
    """
    Detects faces in a frame and returns the bounding box coordinates.

    Args:
        net: The loaded face detection model.
        frame: The input image frame from the webcam.
        conf_threshold (float): The minimum confidence threshold to detect a face.

    Returns:
        frame: The original, unmodified frame.
        face_boxes: A list of bounding boxes for detected faces.
    """
    frame_opencv_dnn = frame.copy()
    frame_height = frame_opencv_dnn.shape[0]
    frame_width = frame_opencv_dnn.shape[1]
    blob = cv2.dnn.blobFromImage(frame_opencv_dnn, 1.0, (300, 300), [104, 117, 123], True, False)

    net.setInput(blob)
    detections = net.forward()
    face_boxes = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            x1 = int(detections[0, 0, i, 3] * frame_width)
            y1 = int(detections[0, 0, i, 4] * frame_height)
            x2 = int(detections[0, 0, i, 5] * frame_width)
            y2 = int(detections[0, 0, i, 6] * frame_height)
            face_boxes.append([x1, y1, x2, y2])
    return frame, face_boxes


# --- Main Application Logic ---

# Define file paths for the models
# Make sure these files are in the same directory as your script
face_proto = r"C:\Users\asus\Documents\Projects\Age detection\opencv_face_detector.pbtxt"
face_model = r"C:\Users\asus\Documents\Projects\Age detection\opencv_face_detector_uint8.pb"
age_proto = r"C:\Users\asus\Documents\Projects\Age detection\age_deploy.prototxt"
age_model = r"C:\Users\asus\Documents\Projects\Age detection\age_net.caffemodel"

# Pre-trained model constants
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
age_list = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# Load the pre-trained models from disk
try:
    face_net = cv2.dnn.readNet(face_model, face_proto)
    age_net = cv2.dnn.readNet(age_model, age_proto)
except cv2.error as e:
    print("Error loading model files. Please check if the paths are correct and the files are in the same directory.")
    print(e)
    exit()


# Start video capture from the default webcam
video = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not video.isOpened():
    print("Error: Could not open webcam.")
    exit()

padding = 20

while cv2.waitKey(100) < 0:
    # Read a frame from the webcam
    has_frame, frame = video.read()
    if not has_frame:
        cv2.waitKey()
        break

    # Detect faces in the frame
    frame, face_boxes = detect_face_boxes(face_net, frame)

    if not face_boxes:
        print("No face detected")

    for face_box in face_boxes:
        # Extract the face from the frame
        face = frame[max(0, face_box[1]-padding):
                   min(face_box[3]+padding, frame.shape[0]-1),
                   max(0, face_box[0]-padding):
                   min(face_box[2]+padding, frame.shape[1]-1)]

        if face.size == 0:
            continue

        # Create a blob from the face image
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
        
        # Predict the age
        age_net.setInput(blob)
        age_preds = age_net.forward()
        age = age_list[age_preds[0].argmax()]
        
        # Display the age on the frame
        cv2.putText(frame, f'Age: {age}', (face_box[0], face_box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(frame, (face_box[0], face_box[1]), (face_box[2], face_box[3]), (0, 255, 0), 2)


    # Display the resulting frame
    cv2.imshow("Age Detector", frame)

    # Exit the loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture object and close all windows
video.release()
cv2.destroyAllWindows()
