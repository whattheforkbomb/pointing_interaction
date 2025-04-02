Tracking software required for use with Mixed Reality headset (HMD).

Though we get native hand tracking from most HMDs, this is limited to an FoV closely matching the rendered FoV, which is not suitable for casual or gaze-less interactions. As such we may want to extend HMD functionality with additional sensing, such as using LeapMotion controllers.
As such we will need to provide a method to track the hand around the HMD, regardless of sensing tech, producing a common skeleton/model that could then be used within a gesture recognition and pointing prediction tool. Ideally this should also be something general enough that we could develop the recognition and prediction models to be agnostic of tracking tech (e.g. also use in UbiComp setting without HMD).

## Tech
- Meta Quest Pro?
- LeapMotion Controller 1 (maybe 2?)

Need to determine how to integrate the additional hand tracking hardware onto and into the HMD.