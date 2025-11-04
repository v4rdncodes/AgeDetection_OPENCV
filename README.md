# Real-Time Age Detection with OpenCV

This project uses Python and OpenCV's Deep Neural Network (DNN) module to perform real-time face detection and age estimation from a live webcam feed.

![A demo of the age detection app showing a face with a bounding box and an age label like '(25-32)'](demo.png)

*(You can replace `demo.png` with a screenshot or GIF of your application running)*

## How It Works

The script uses two pre-trained Caffe models:
1.  **Face Detector:** A model to find and draw bounding boxes around faces in the video stream.
2.  **Age Predictor:** A model that takes the detected face as input and predicts an age bracket.

The application captures video from your webcam, processes each frame to find faces, runs age prediction on each face, and then displays the output with the bounding box and estimated age.

## Features
* Real-time face detection
* Age estimation (predicts in brackets)
* Uses a live webcam feed
* Lightweight and based on OpenCV's DNN module

## Requirements

* Python 3.x
* OpenCV (`opencv-python`)

## Setup Instructions

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/your-username/your-repository-name.git](https://github.com/your-username/your-repository-name.git)
    cd your-repository-name
    ```

2.  **Install the required Python library:**
    ```sh
    pip install opencv-python
    ```

3.  **Download the Pre-trained Models**

    This script requires **four** model files. You need to download them and place them in the project directory.
    
    * **Face Model:**
        * `opencv_face_detector.pbtxt`
        * `opencv_face_detector_uint8.pb`
    
    * **Age Model:**
        * `age_deploy.prototxt`
        * `age_net.caffemodel`

    You can find these models in the [OpenCV GitHub repository](https://github.com/opencv/opencv_3rdparty) or from various OpenCV DNN tutorials online.

4.  **Update Model Paths in the Code**

    By default, the script assumes the model files are in the **same directory** as the Python script. If you placed them there, update the paths in your script to be relative:

    ```python
    # Define file paths for the models
    # Make sure these files are in the same directory as your script
    face_proto = "opencv_face_detector.pbtxt"
    face_model = "opencv_face_detector_uint8.pb"
    age_proto = "age_deploy.prototxt"
    age_model = "age_net.caffemodel"
    ```
    (Your original code used absolute paths, which will not work for other users. Using relative paths like this is the standard practice for GitHub projects.)

## Usage

Once you have installed the requirements and correctly pointed the script to the model files, you can run it:

```sh
python your_script_name.py