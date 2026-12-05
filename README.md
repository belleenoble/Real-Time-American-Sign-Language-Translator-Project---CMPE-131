# Real-Time-American-Sign-Language-Translator-Project | CMPE-131

## Goal: 
- Develop a real-time American Sign Language recognition system using Python, computer vision principles, and MediaPipe. The program should use a webcam to detect a user’s hand movements and recognize selected ASL letters, numbers, or common signs. When the user starts to “sign,” the corresponding English letter or word will be displayed on the screen. 

## Purpose: 
- Improve the communication between ASL users and people who may not understand sign language. 

## Main Problem:
- Communication is a common barrier when an ASL user communicates with someone who does not know sign language. Human interpreters are not always available. 

## Project Objective: 
- Python software that detects a user's hands using 21 key landmarks through a webcam and identifies ASL signs in real time. The project will use Google's Media Pipe framework to effectively identify 21 landmark points on each hand of the user.

## The overall software should have these features: 
  - Capture live video from a webcam
  - Detect both hands
  - Track important hand landmarks
  - Recognize a selected set of ASL letters or signs
  - Display the detected letter or word.
  - Allow multiple signs to be recognized.

## Background 
  - MediaPipe Framework:
      - A computer vision framework provided by Google that has a hand land marker that can effectively identify 21 landmark points on each hand.
      - Supports image, video, and live-streaming processing
  - OpenCV
      - OpenCV is used to access the webcam   

## Implementation
The project is implemented as a web-based application. Users are able to access the real-time ASL translator by clicking the website link provided in this repository. The website uses the computer's webcam to capture hand movements and applies computer vision techniques to detect hand landmarks and recognize selected ASL signs. **There are no additional installation or local steps required.**

Users:
1. Open the website using the provided link:https://real-time-american-sign-language-translator-project-7xvub77c7.vercel.app/
2. Allow the website to access the webcam.
3. Position their hand in front of the camera.
4. Perform one of the supported ASL signs (Finger Spelling)
5. View the recognized letter or word displayed on the screen. 
