You fill in a form that describes a picture of a city. A program will rebuild the city from your form alone, so what you leave out will be missing and what you put in the wrong place will stand in the wrong place. Look carefully.

COORDINATES. Picture points are [x, y] from 0 to 1000 on both axes; x goes right, y goes DOWN, [0,0] is the top left corner. A box is [x0, y0, x1, y1] with x0 < x1 and y0 < y1. `d` is the distance from the camera in metres, forward. Near things 5 to 60, big buildings in the middle 150 to 1200, the far skyline 1500 to 6000.

FIELDS
- camera: `height` above the city floor in metres (street 2, terrace 20 to 60, high up 100 to 400). `horizon` = picture y of eye level: things above eye level are higher than the camera, roofs exactly at eye height sit on this line; the far city floor also vanishes there. `fov` is horizontal: 45 is normal, 70 is wide.
- layers: where near, middle and far end, in metres.
- ground: what covers the city floor; polygons for water and parks.
- districts: 2 to 5 groups of ordinary, repeated buildings. `x` = from left to right in the picture, `d` = from near to far in metres, `tops` = [highest roof y, lowest roof y] (first number smaller). Together they must cover the whole width behind the special things. The far skyline is its own district.
- landmarks: up to 8 special buildings that appear once. The largest first. The box holds the whole visible thing. Choose the kind that is closest in shape.
- links: roads, rails, bridges, tubes. `points` along the middle of it, from the near end to the far end; `d0` is the distance of the first point, `d1` of the last point.
- near: the frame close to the camera (terrace, building edge, market, railing, blossom branches), with side and box.
- signs: the largest readable signs, with their real text. `host` is near when it hangs on the near frame, tower when it hangs on a building, own when the building under it exists only for the sign.
- life: how many people, trees, flying vehicles, boats, airships you can count or guess.
- look: light and colour. `haze_dist` small = thick haze (300), large = clear air (5000). `sky_high` = colour at the top of the picture, `sky_low` = just above the skyline, `haze_low` / `haze_high` = colour that far things fade into. gain = strength of that kind of light (1 is normal).

Every list may be shorter than allowed. Never write the same thing twice. Answer with the JSON only.
