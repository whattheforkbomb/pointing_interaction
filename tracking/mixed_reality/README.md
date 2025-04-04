Tracking software required for use with Mixed Reality headset (HMD).

Though we get native hand tracking from most HMDs, this is limited to an FoV closely matching the rendered FoV, which is not suitable for casual or gaze-less interactions. As such we may want to extend HMD functionality with additional sensing, such as using LeapMotion controllers.
As such we will need to provide a method to track the hand around the HMD, regardless of sensing tech, producing a common skeleton/model that could then be used within a gesture recognition and pointing prediction tool. Ideally this should also be something general enough that we could develop the recognition and prediction models to be agnostic of tracking tech (e.g. also use in UbiComp setting without HMD).

## Tech
- Meta Quest Pro?
- LeapMotion Controller 1 (maybe 2?)


## Outstanding Questions:
- Verify hand-tracking FoV of chosen HMD, as may require additional hardware to track out-of-view and casual gestures.
    - Need to determine how to integrate the additional hand tracking hardware onto and into the HMD.
    - For the leap motion, do we get any arm pose, or just hand? \
        May require IK comp to get any arm pose for behaviour classification, which may mean we lose behaviour classification for subsequent pointing detection and prediction...
- Can we run ML on-device, or will we need to run a service on a machine the HMD is tethered to, and communicate data between devices?
    - Looks like can run ML models via UnrealEngine, if they'be been exported in the ONNX format.\
        Unsure about Unity. Looks like there is some ML/AI agents, but need to investigate further.
