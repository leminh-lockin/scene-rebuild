# Demo: a living room from one photo

| File | What it shows |
|---|---|
| `01_photo.jpg` | the only input |
| `02_scene.jpg` | the 3D scene from the same place |
| `03_before_after_15.jpg`, `04_before_after_45.jpg` | top row: first method. Bottom row: current method. The camera turns 15° and 45° |
| `walk.mp4` | a 12-second walk through the room |
| `05_moved_furniture.jpg` | furniture moved, a plant added |
| `06_evening_light.jpg` | the same room with evening light |
| `living_room.blend` | the scene, for Blender 5.3.1. All textures are inside the file |

`living_room.blend` is 118 MB, so it is not in Git. GitHub refuses files over 100 MB. Download it from the [releases page](https://github.com/leminh-lockin/scene-rebuild/releases).

In the `.blend` file, the camera `InputCamera` stands where the photo was taken. Things that the photo does not show are guesses. They are in the collection `inferred`.

## One failure

![The city scene](FAILURE_city_09.jpg)

`FAILURE_city_09.jpg` comes from another experiment: a model fills in a form about a city picture, and code builds the city. This one **missed its goal** (outline match 0.57, goal 0.60). Some buildings look like dark lumps, the train is too small and stands at the wrong angle, and much detail is missing. The input picture is not here, because the right to share it is not clear.

## Credits

- Photo: "A standard living room in Accra" by Kwameghana, CC BY-SA 4.0, <https://commons.wikimedia.org/wiki/File:A_standard_living_room_in_Accra.jpg>. It was resized. The living-room pictures, the video and the 3D scene are made from it, so share them under the same licence, with this credit.
- Textures: Poly Haven, CC0.
- The camera and depth come from MoGe-1, which is for non-commercial use.
