"""Second independent set of procedural benchmark scenes."""

import math
import random


def _ambient(b, color, strength):
    world = b.bpy.context.scene.world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*color, 1)
    background.inputs["Strength"].default_value = strength


def _rod(b, name, start, end, radius, material):
    start, end = b.Vector(start), b.Vector(end)
    axis = end - start
    rod = b.cyl(name, radius, axis.length, (start + end) / 2, material, verts=20)
    rod.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()
    return rod


def _mesh(b, name, vertices, faces, material):
    mesh = b.bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = b.bpy.data.objects.new(name, mesh)
    b.bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def _sandstone_ledge(b, name, center, size, stone, strata, rng):
    x, y = center
    width, depth, height = size
    sides = 10
    rim = []
    for i in range(sides):
        angle = (i + rng.uniform(-.19, .19)) * math.tau / sides
        radius = rng.uniform(.80, 1.08)
        rim.append((math.cos(angle) * radius, math.sin(angle) * radius,
                    rng.uniform(-.11, .11)))
    levels = ((-.12, .94), (.12, 1.0), (.38, .89), (.55, .96), (.71, .87), (.94, .68))
    vertices = []
    for elevation, inset in levels:
        for dx, dy, rise in rim:
            vertices.append((x + width * .5 * (dx * inset + elevation * .18),
                             y + depth * .5 * (dy * inset + elevation * .13),
                             height * (elevation + rise) - .02))
    faces = [tuple(reversed(range(sides)))]
    for level in range(len(levels) - 1):
        lower = level * sides
        upper = lower + sides
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend(((lower + i, lower + j, upper + j),
                          (lower + i, upper + j, upper + i)))
    top = (len(levels) - 1) * sides
    vertices.append((x + width * .08, y + depth * .06, height - .02))
    faces.extend((top + i, top + (i + 1) % sides, len(vertices) - 1) for i in range(sides))
    ledge = _mesh(b, name, vertices, faces, stone)
    ledge.data.materials.append(strata)
    for face in ledge.data.polygons[1 + 4 * sides:1 + 6 * sides]:
        face.material_index = 1


def heldout2_interior(b):
    terrazzo = b.material("Cream terrazzo", (.57, .51, .39), kind="noise",
                          color2=(.72, .66, .54), scale=45)
    green = b.material("Deep green plaster", (.046, .19, .135), kind="noise",
                       color2=(.065, .24, .17), scale=6)
    felt = b.material("Olive acoustic felt", (.24, .30, .13), kind="noise",
                      color2=(.30, .35, .18), scale=36)
    trim = b.material("Pale oak", (.58, .39, .19), kind="wood",
                      color2=(.72, .58, .34), scale=4)
    enamel = b.material("Red lacquer", (.33, .042, .033), .32)
    ivory = b.material("Ivory", (.85, .78, .61), .35)
    black = b.material("Ebony", (.028, .021, .019), .38)
    brass = b.material("Brass", (.60, .41, .13), .31, .58)
    amber = b.material("Honey varnish", (.66, .29, .065), .31, kind="wood",
                       color2=(.83, .48, .15), scale=2)

    b.box("ground", (9.0, 8.5, .16), (0, -.95, -.08), terrazzo)
    b.box("wall_back", (9.0, .16, 3.6), (0, 3.30, 1.80), green)
    b.box("wall_right", (.16, 8.5, 3.6), (3.85, -.95, 1.80), green)
    b.box("wall_partition", (2.30, .18, 2.75), (-2.61, 1.57, 1.375), green)
    b.box("wall_partition_cap", (.065, .22, 2.77), (-1.46, 1.57, 1.385), trim)
    b.box("wall_baseboard", (8.25, .043, .14), (-.31, 3.195, .07), trim)
    panels = []
    for x in (-.96, .14, 1.24, 2.34):
        panels.append(b.box("absorber", (.93, .09, 1.65), (x, 3.17, 2.04), felt, bevel=.035))
        for z in (1.55, 1.88, 2.21, 2.54):
            panels.append(b.box("panel seam", (.81, .012, .018), (x, 3.12, z), green))
    b.join("wall_acoustic_panels", panels)

    x, y = .99, 2.23
    piano = [
        b.box("case", (1.79, .55, 1.08), (x, y, .68), enamel, bevel=.034),
        b.box("lid", (1.87, .62, .072), (x, y, 1.24), enamel, bevel=.025),
        b.box("key bed", (1.79, .34, .10), (x, y - .35, .635), enamel, bevel=.025),
        b.box("fallboard", (1.55, .044, .13), (x, y - .292, .79), enamel, bevel=.012),
        b.box("music rack", (.57, .034, .23), (x, y - .298, 1.07), enamel, bevel=.012),
        b.box("rack ledge", (.58, .11, .025), (x, y - .336, .958), trim, bevel=.006),
    ]
    for offset in (-.807, .807):
        piano.extend([
            b.box("cheek", (.16, .31, .12), (x + offset, y - .39, .71), enamel, bevel=.020),
            b.box("front support", (.105, .12, .62), (x + offset, y - .435, .32), enamel,
                  bevel=.020),
            b.box("foot", (.17, .70, .10), (x + offset, y - .14, .05), black, bevel=.017),
        ])
    for i in range(24):
        key_x = x + (i - 11.5) * .061
        piano.append(b.box("white key", (.057, .224, .032), (key_x, y - .401, .695),
                           ivory, bevel=.004))
        if i < 23 and i % 7 in (0, 1, 3, 4, 5):
            piano.append(b.box("black key", (.034, .132, .032), (key_x + .0305, y - .355, .722),
                               black, bevel=.005))
    for offset in (-.11, 0, .11):
        piano.append(b.box("pedal", (.049, .20, .033), (x + offset, y - .31, .106), brass,
                           bevel=.010))
    b.join("upright_piano", piano)

    x, y = -.92, .40
    outline = [
        (0, .13), (-.16, .16), (-.245, .24), (-.255, .37), (-.208, .46),
        (-.143, .53), (-.163, .63), (-.143, .72), (-.081, .765),
        (.081, .765), (.143, .72), (.163, .63), (.143, .53), (.208, .46),
        (.255, .37), (.245, .24), (.16, .16),
    ]
    count = len(outline)
    body = _mesh(b, "guitar body",
                 [(x + dx, y + back + .22 * z, z) for back in (.065, -.065)
                  for dx, z in outline],
                 [tuple(range(count)), tuple(reversed(range(count, 2 * count)))]
                 + [(i, i + count, (i + 1) % count + count, (i + 1) % count)
                    for i in range(count)], amber)
    bevel = body.modifiers.new("Rounded binding", "BEVEL")
    bevel.width, bevel.segments = .018, 3
    b.bpy.context.view_layer.objects.active = body
    b.bpy.ops.object.modifier_apply(modifier=bevel.name)
    guitar = [body, _rod(b, "neck", (x, y + .09, .68), (x, y + .24, 1.30), .044, black)]
    for name, size, z, material in (
        ("headstock", (.127, .045, .19), 1.32, amber),
        ("bridge", (.163, .030, .045), .35, black),
    ):
        part = b.box(name, size, (x, y - .072 + .22 * z, z), material, bevel=.012)
        part.rotation_euler.x = -.216
        guitar.append(part)
    for radius, depth, material in ((.083, -.068, trim), (.065, -.074, black)):
        rosette = b.cyl("sound hole", radius, .008, (x, y + depth + .22 * .55, .55), material)
        rosette.rotation_euler.x = math.pi / 2 - .216
        guitar.append(rosette)
    stand_top = (x, y + .235, .68)
    for dx in (-.26, .26):
        foot = (x + dx, y - .105, .027)
        guitar.extend([
            _rod(b, "stand", foot, stand_top, .024, black),
            _rod(b, "cradle", (x + dx * .60, y + .02, .16),
                 (x + dx * .60, y - .14, .16), .024, black),
        ])
    guitar.append(_rod(b, "rear leg", (x, y + .45, .027), stand_top, .024, black))
    b.join("acoustic_guitar_and_stand", guitar)

    _ambient(b, (.62, .71, .62), .23)
    b.area((3.45, 1.65, 3.75), (.45, .85, .30), 2.15, 390, (1, .92, .76))
    b.area((-2.2, -.6, 2.65), (.7, 1.6, .8), 2.65, 85, (.82, .95, 1))
    b.camera((-1.85, -2.90, 3.52), (.60, 1.58, .60), 74)
    return ["upright_piano", "acoustic_guitar_and_stand"]


def heldout2_outdoor(b):
    sand = b.material("Apricot sand", (.53, .251, .122), kind="noise",
                      color2=(.67, .37, .195), scale=8)
    stone = b.material("Red sandstone", (.44, .16, .089), kind="noise",
                       color2=(.61, .29, .16), scale=5)
    strata = b.material("Pale sandstone", (.63, .355, .218), kind="noise",
                        color2=(.72, .44, .285), scale=5)
    canvas = b.material("Indigo canvas", (.025, .093, .24), kind="noise",
                         color2=(.045, .15, .34), scale=42)
    fly = b.material("Pale canvas", (.69, .69, .49), kind="noise",
                      color2=(.78, .77, .58), scale=40)
    navy = b.material("Navy webbing", (.026, .045, .072))
    yellow = b.material("Saffron moulding", (.86, .40, .036), .43)
    lining = b.material("Warm grey lid", (.68, .65, .51), .52)

    b.box("ground", (140, 143, .16), (0, 39, -.08), sand)
    rng = random.Random(71)
    for i, (x, y, width, depth, height) in enumerate((
        (-8.4, 13.5, 5.9, 4.9, 1.35), (-4.4, 15.8, 4.6, 5.3, .91),
        (-.9, 18.3, 4.7, 5.3, .54), (3.1, 21.3, 4.8, 6.1, .68),
        (7.9, 24.0, 7.2, 6.0, 1.22), (-9.5, 23.5, 9.1, 7.2, 2.80),
        (-5.9, 26.3, 5.6, 6.0, 1.93), (9.8, 34, 14, 8.8, 2.26),
        (-3.6, 6.9, 1.18, .89, .35), (-3.05, 6.75, .52, .65, .19),
        (3.5, 8.6, 1.57, 1.04, .46), (2.77, 8.5, .59, .48, .22),
    )):
        _sandstone_ledge(b, f"ground_ledge_{i}", (x, y), (width, depth, height),
                         stone, strata, rng)

    x, y = -.76, 3.1
    points = [(x + dx, y + dy, z) for dx, dy, z in (
        (-1.07, -.99, .035), (1.00, -.99, .035), (.10, -.83, 1.54),
        (-.88, 1.28, .035), (.88, 1.28, .035), (.12, 1.11, 1.29),
    )]
    door = [(x + dx, y + dy, z) for dx, dy, z in (
        (-.53, -1.000, .085), (.52, -1.000, .085), (.09, -.897, 1.13),
    )]
    tent = [
        _mesh(b, "tent shell", points, [(0, 3, 4, 1), (3, 5, 4), (0, 2, 5, 3),
                                       (2, 1, 4, 5), (0, 1, 2)], canvas),
        _mesh(b, "door panel", door, [(0, 1, 2)], fly),
    ]
    for start, end in ((0, 1), (0, 2), (1, 2), (2, 5), (3, 5), (4, 5)):
        tent.append(_rod(b, "tent binding", points[start], points[end], .018, navy))
    tent.append(_rod(b, "door zipper", ((door[0][0] + door[1][0]) / 2, door[0][1], door[0][2]),
                     door[2], .009, navy))
    b.join("ridge_tent", tent)

    x, y = 1.22, 1.55
    cooler = [
        b.box("insulated body", (.70, .46, .44), (x, y, .24), yellow, bevel=.078),
        b.box("bottom rim", (.655, .423, .087), (x, y, .047), navy, bevel=.034),
        b.box("lid", (.72, .48, .103), (x, y, .465), lining, bevel=.045),
        b.box("latch", (.103, .036, .109), (x, y - .229, .439), navy, bevel=.011),
    ]
    for dx in (-.353, .353):
        cooler.append(b.box("side grip", (.049, .193, .059), (x + dx, y, .339), navy,
                            bevel=.018))
    b.join("camp_cooler", cooler)

    _ambient(b, (.61, .75, 1.0), .59)
    light = b.bpy.data.lights.new("Late sun", "SUN")
    light.energy, light.color, light.angle = 1.75, (1, .88, .73), math.radians(4)
    sun = b.bpy.data.objects.new("Late sun", light)
    b.bpy.context.collection.objects.link(sun)
    sun.rotation_euler = b.Vector((.57, .66, -.48)).to_track_quat("-Z", "Y").to_euler()
    b.camera((.95, -4.32, .91), (.01, 3.45, .85), 38)
    return ["ridge_tent", "camp_cooler"]


def heldout2_street(b):
    road = b.material("Blue asphalt", (.105, .12, .19), kind="noise",
                      color2=(.14, .16, .24), scale=24)
    stone = b.material("Mauve paving", (.36, .32, .40), kind="checker",
                       color2=(.30, .27, .35), scale=1.65)
    curb = b.material("Granite curb", (.40, .40, .48))
    plaster = b.material("Blue stucco", (.12, .19, .38), kind="noise",
                         color2=(.18, .25, .47), scale=7)
    pilaster = b.material("Painted pilasters", (.23, .31, .50))
    door = b.material("Indigo door", (.065, .080, .19))
    glass = b.material("Lit glass", (.62, .34, .13), .36, emit=.55)
    bone = b.material("Crosswalk paint", (.64, .60, .51))
    fabric = b.material("Apricot umbrella", (.76, .26, .12), .83)
    panels = b.material("Coral umbrella", (.59, .12, .105), .83)
    aqua = b.material("Aqua enamel", (.05, .59, .53), .38, .17)
    tire = b.material("Graphite rubber", (.041, .039, .065))
    metal = b.material("Satin aluminium", (.42, .49, .60), .36, .48)

    b.box("ground", (43, 26, .14), (0, 0, -.07), road)
    b.box("sidewalk", (30, 4.50, .18), (0, 2.5, .09), stone)
    b.box("sidewalk_curb", (30, .19, .19), (0, .26, .095), curb, bevel=.025)
    b.join("ground_crossing", [
        b.box("stripe", (.32, 3.0, .009), (x, -1.57, .0045), bone, bevel=.004)
        for x in (-3.53, -2.99, -2.45, -1.91, -1.37)
    ])

    b.box("building_arcade", (17.1, 4.40, 4.7), (.35, 6.88, 2.35), plaster, bevel=.04)
    details = [
        b.box("belt course", (17.28, .27, .20), (.35, 4.63, 3.04), pilaster, bevel=.025),
        b.box("cornice", (17.35, .42, .23), (.35, 4.57, 4.61), pilaster, bevel=.026),
    ]
    for x in (-5.50, -2.83, -.16, 2.51, 5.18):
        details.extend([
            b.box("recess", (1.89, .13, 2.35), (x, 4.625, 1.175), door, bevel=.087),
            b.box("transom", (1.65, .050, .37), (x, 4.545, 2.068), glass, bevel=.021),
            b.box("upper sill", (1.08, .23, .092), (x, 4.60, 3.40), pilaster, bevel=.012),
            b.box("upper window", (.91, .10, .70), (x, 4.61, 3.82), door, bevel=.027),
        ])
        for dx in (-.413, .413):
            details.append(b.box("shop window", (.775, .049, 1.18), (x + dx, 4.545, 1.25),
                                 glass, bevel=.020))
        for dx in (-.083, .083):
            details.append(b.box("door pull", (.038, .053, .17), (x + dx, 4.497, 1.02),
                                 metal, bevel=.014))
        for dx in (-1.14, 1.14):
            details.append(b.box("pilaster", (.18, .30, 2.98), (x + dx, 4.60, 1.49),
                                 pilaster, bevel=.023))
    b.join("building_arcade_trim", details)

    x, y = 1.36, 2.92
    umbrella = [
        b.cyl("weighted base", .285, .082, (x, y, .221), tire),
        b.cyl("pole", .031, 2.23, (x, y, 1.34), metal),
    ]
    rim = [(x + 1.05 * math.cos(i * math.tau / 8), y + 1.05 * math.sin(i * math.tau / 8),
            2.10) for i in range(8)]
    peak = (x, y, 2.48)
    for i, corner in enumerate(rim):
        next_corner = rim[(i + 1) % len(rim)]
        middle = ((corner[0] + next_corner[0]) / 2, (corner[1] + next_corner[1]) / 2, 2.06)
        umbrella.append(_mesh(b, "canopy panel", [peak, corner, middle, next_corner],
                              [(0, 1, 2), (0, 2, 3)], fabric if i % 2 else panels))
        skirt = [point for edge in (corner, middle, next_corner)
                 for point in (edge, (edge[0], edge[1], edge[2] - .12))]
        umbrella.append(_mesh(b, "canopy skirt", skirt, [(0, 1, 3, 2), (2, 3, 5, 4)],
                              fabric if i % 2 else panels))
        umbrella.append(_rod(b, "rib", peak, corner, .012, metal))
    b.join("patio_umbrella", umbrella)

    center = (-1.32, 1.13)
    heading = .48

    def point(x, y, z):
        return (center[0] + x * math.cos(heading) - y * math.sin(heading),
                center[1] + x * math.sin(heading) + y * math.cos(heading), .18 + z)

    scooter = [
        b.box("deck", (.88, .24, .102), point(-.06, 0, .181), aqua, rot=heading, bevel=.035),
        b.box("grip pad", (.72, .185, .016), point(-.08, 0, .235), tire,
              rot=heading, bevel=.006),
        _rod(b, "steerer", point(.50, 0, .18), point(.31, 0, 1.04), .032, aqua),
        _rod(b, "handlebar", point(.31, -.255, 1.04), point(.31, .255, 1.04), .023, metal),
        _rod(b, "kickstand", point(-.22, .10, .16), point(-.27, .20, .019), .020, metal),
    ]
    for at in (-.56, .51):
        for radius, width, material in ((.135, .081, tire), (.073, .091, metal)):
            scooter.append(_rod(b, "wheel", point(at, -width / 2, .135),
                                point(at, width / 2, .135), radius, material))
    for side in (-1, 1):
        scooter.append(_rod(b, "grip", point(.31, side * .17, 1.04),
                            point(.31, side * .273, 1.04), .033, tire))
    b.join("kick_scooter", scooter)

    _ambient(b, (.50, .59, 1), .43)
    b.area((-4.7, 2.75, 4.90), (-.5, 1, 0), 2.65, 560, (.72, .80, 1))
    b.area((1.8, 3.9, 2.8), (1.4, 1.1, 0), 1.6, 92, (1, .61, .36))
    b.camera((3.82, -6.65, 5.22), (-.73, 2.70, 1.31), 44)
    return ["patio_umbrella", "kick_scooter"]


SCENES = {
    "heldout2_interior": heldout2_interior,
    "heldout2_outdoor": heldout2_outdoor,
    "heldout2_street": heldout2_street,
}
