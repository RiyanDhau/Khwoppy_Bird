Put your two images in this folder:

  character.png   your character (transparent PNG works best; jpg/webp also fine)
  background.png  your background (any size, it is scaled and cropped to fit)

If a file is missing, the game uses a built-in bird / mountain background.

Camera control also needs the MediaPipe face model:

  face_landmarker.task   face_landmarker (float16) model, already included here

If that file is missing, it can be downloaded from:
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

The game then runs with mouse control (same as --mouse) if the model is still missing.
