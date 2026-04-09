# POV Hand-gesture Recognition Design

## Tldr;

![](imgs/framework.png "System Framework")

## Quick Run

### PC -> Raspberry -> PC Test

Real-time camera capture at PC, sent to Raspberry via 2.4G WiFi.

Mediapipe-gesture run at Raspberry, obtaining 21 key points, feedback to PC via bluetooth

#### Preliminaries

python=3.11.2, mediapipe=0.10.18

Raspberry Pi connected to PC's hotspot

#### at PC

run *util/send_PC.py*

run *pc_ble_hand_3d_viewer.py*

#### at Raspberry Pi

run *pi/receiver_mediapipe_ble_pi.py*

## Description
