# Licences and credits

**The code is under the GNU AGPL-3.0** (see `../LICENSE`). Anyone may use and change it, but must share the source code under the same licence. It fits two things that the code depends on: Blender scripts need a licence that is compatible with the GPL, and `pymeshfix` is marked AGPL-3.0.

**This licence covers the code only.** The pictures, video and 3D scenes have their own licences below.

This page is a careful list, not legal advice.

## Pictures

| Picture | Made by | Licence |
|---|---|---|
| Living room: [A standard living room in Accra](https://commons.wikimedia.org/wiki/File:A_standard_living_room_in_Accra.jpg) | Kwameghana | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), resized |
| Old street: [Rothenburg-ob-der-Tauber, calles 06](https://commons.wikimedia.org/wiki/File:Rothenburg-ob-der-Tauber,_calles_06.jpg) | LBM1948 | CC BY-SA 4.0, resized |
| Bedroom: [Vogtsbauernhof Ortenauhaus 006](https://commons.wikimedia.org/wiki/File:2023-07-30_Vogtsbauernhof_Ortenauhaus_006.jpg) | Ahmet Düz, Dreiländer- & Oberrheinfotograf | CC BY-SA 4.0, resized |
| Barbershop: our render of a Blender demo scene | Blender Foundation | CC BY |
| Classroom: our render of a Blender demo scene | Blender demo files | CC0 |
| City picture 09 | – | **Right to share not clear, so it is not in this package** |

The living-room renders, sheets, video and `.blend` file come from Kwameghana's photo. Share them under CC BY-SA 4.0 with the credit. The same holds for the old street and LBM1948's photo.

## What is inside the scenes

| Scene | In the file |
|---|---|
| Living room | Poly Haven textures (CC0), code, and meshes from TRELLIS.2 for the sofas, armchairs and white chair |
| Old street | Poly Haven textures (CC0), code |
| Classroom | Poly Haven textures (CC0), code, small pieces of the input picture on flat posters |
| Barbershop | Poly Haven textures (CC0), code, small pieces of the input picture in the picture frames |

## Models (none are in this package)

| Model | Used for | Licence |
|---|---|---|
| MoGe-1 | camera and depth of every scene | **Conflict:** the model page says MIT, the official README says CC BY-NC-SA 4.0. Treat it as **non-commercial** |
| SAM 2.1, Depth Anything V2 Small | outlines, depth | Apache-2.0 |
| TRELLIS.2 | meshes of the soft furniture, two city buildings | MIT. It uses DINOv3 parts, which have Meta's own licence |
| FLUX.2 klein 4B | helper views, painted test pictures | Apache-2.0 |
| TripoSR | first method | MIT |
| LaMa | first method | Apache-2.0 |
| LPIPS | measuring | BSD-2-Clause |
| Qwen3.5-9B, Qwen3.6-35B-A3B | city forms | Apache-2.0 |
| FLUX 3 Image Klein | tried, in no final scene | FLUX Kommunity License, limited use (`licenses/`) |
| Pixal3D | tried, in no final scene | not clear. Check it before any commercial use |

## Programs and packages (none are in this package)

| Name | Licence |
|---|---|
| Blender | GPL-3.0 or later |
| ComfyUI (runs as a separate program) | GPL-3.0 |
| Noto fonts (signs of the city) | SIL Open Font License 1.1 |
| **pymeshfix** | **AGPL-3.0** |
| **NVIDIA CUDA packages** (installed with PyTorch) | **NVIDIA's own licence** |
| PyTorch, torchvision, NumPy, SciPy, scikit-image, OpenCV, Transformers, trimesh and the rest of `requirements.lock.txt` | permissive (MIT, BSD, Apache-2.0, PSF, ISC, MPL-2.0 and similar) |

The package licences were read from the installed packages on 31 December 2026.
