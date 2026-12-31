"""Independent scene builders for the procedural benchmark."""

import math
import random


def _daylight(b, sky, strength, sun_color, energy, tilt, bearing):
    world = b.bpy.context.scene.world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (*sky, 1)
    background.inputs["Strength"].default_value = strength

    light = b.bpy.data.lights.new("Daylight", "SUN")
    light.energy, light.color, light.angle = energy, sun_color, math.radians(7)
    sun = b.bpy.data.objects.new("Daylight", light)
    b.bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(tilt), 0, math.radians(bearing))


def heldout_interior(b):
    plaster = b.material("Lilac plaster", (.39, .37, .49), kind="noise",
                         color2=(.43, .42, .54), scale=9)
    trim = b.material("Chalk trim", (.67, .69, .72))
    tile = b.material("Workshop tile", (.39, .42, .45), kind="checker",
                      color2=(.32, .35, .39), scale=2.1)
    rubber = b.material("Rubber mat", (.17, .18, .23), kind="noise", scale=28)
    steel = b.material("Powder-coated steel", (.10, .12, .20), .45, .28)
    maple = b.material("Pale work surface", (.54, .46, .30), kind="wood",
                       color2=(.68, .60, .42), scale=2)
    glaze = b.material("Mustard glaze", (.78, .43, .045), .26, kind="noise",
                       color2=(.93, .57, .08), scale=9)
    seat = b.material("Ochre vinyl", (.63, .29, .055), .53)
    glass = b.material("Frosted glass", (.50, .61, .73), .32, emit=.16)

    b.box("ground", (7.8, 7.4, .12), (0, -.6, -.06), tile)
    b.box("wall_back", (7.8, .16, 3.3), (0, 3.1, 1.65), plaster)
    b.box("wall_left", (.16, 7.4, 3.3), (-3.55, -.6, 1.65), plaster)
    b.box("wall_ceiling", (7.8, 8.0, .12), (0, -.85, 3.35), plaster)
    b.box("wall_baseboard_back", (7.1, .05, .12), (0, 2.995, .06), trim)
    b.box("wall_baseboard_left", (.05, 7.2, .12), (-3.445, -.61, .06), trim)
    b.join("wall_window", [
        b.box("frame", (2.35, .10, 1.05), (-.63, 2.99, 2.13), trim, bevel=.018),
        b.box("pane", (1.06, .022, .87), (-1.18, 2.93, 2.13), glass),
        b.box("pane", (1.06, .022, .87), (-.08, 2.93, 2.13), glass),
        b.box("sill", (2.44, .25, .065), (-.63, 2.93, 1.58), trim, bevel=.012),
    ])
    b.box("rug_work_mat", (2.25, 1.26, .018), (-.30, -.20, .009), rubber, bevel=.008)

    bench = [b.box("top", (2.45, .85, .105), (-.30, .93, .9475), maple, bevel=.024)]
    for x in (-1.39, .79):
        for y in (.61, 1.25):
            bench.append(b.box("leg", (.075, .075, .91), (x, y, .455), steel, bevel=.008))
    bench.append(b.box("brace", (2.18, .055, .085), (-.30, 1.25, .30), steel))
    b.join("workbench", bench)

    jar_x, jar_y = .44, .93
    b.join("glazed_jar", [
        b.cyl("foot", .19, .06, (jar_x, jar_y, 1.03), glaze, r2=.22),
        b.cyl("belly", .22, .31, (jar_x, jar_y, 1.215), glaze, r2=.245),
        b.cyl("shoulder", .245, .13, (jar_x, jar_y, 1.435), glaze, r2=.15),
        b.cyl("lid", .164, .05, (jar_x, jar_y, 1.515), glaze, r2=.135),
        b.ball("knob", .048, (jar_x, jar_y, 1.56), glaze),
    ])

    stool_x, stool_y = -.78, -.04
    stool = [b.cyl("seat", .27, .084, (stool_x, stool_y, .616), seat)]
    for x in (-.142, .142):
        for y in (-.142, .142):
            stool.append(b.cyl("leg", .033, .558, (stool_x + x, stool_y + y, .297), steel))
    for y in (-.142, .142):
        stool.append(b.box("rung", (.29, .034, .034), (stool_x, stool_y + y, .23), steel))
    b.join("shop_stool", stool)

    b.area((-1.0, -2.1, 2.9), (-.3, .8, .65), 2.65, 190, (.93, .96, 1))
    b.area((-1.2, 2.8, 2.12), (-.2, .2, .6), 1.65, 55, (.79, .87, 1))
    b.area((2.3, -.2, 2.4), (-.3, .7, 1), 1.5, 55, (1, .88, .70))
    b.camera((2.15, -4.68, 1.32), (-.30, 1.20, 1.15), 47)
    return ["workbench", "glazed_jar", "shop_stool"]


def heldout_yard(b):
    grass = b.material("Dry lawn", (.21, .26, .087), kind="noise",
                       color2=(.32, .35, .135), scale=3.5)
    gravel = b.material("Fine gravel", (.46, .40, .315), kind="noise",
                        color2=(.28, .25, .209), scale=27)
    timber = b.material("Weathered cedar", (.32, .23, .16), kind="wood",
                        color2=(.41, .32, .24), scale=3.5)
    cap = b.material("Fence trim", (.32, .30, .25), kind="noise", scale=11)
    bench_paint = b.material("Garden green", (.055, .19, .125), .51)
    terracotta = b.material("Terracotta", (.50, .165, .094), kind="noise",
                            color2=(.61, .23, .12), scale=12)
    earth = b.material("Potting soil", (.092, .064, .037), kind="noise", scale=24)
    leaf = b.material("Sage foliage", (.22, .34, .15), kind="noise",
                      color2=(.34, .45, .24), scale=14)
    cart_paint = b.material("Blue enamel", (.045, .23, .40), .42, .2)
    rubber = b.material("Wheel rubber", (.034, .034, .037))
    steel = b.material("Galvanized steel", (.28, .31, .33), .4, .65)

    b.box("ground", (180, 180, .12), (0, 19, -.06), grass)
    b.box("ground_path", (2.15, 13.0, .025), (1.32, 2.15, .0125), gravel)
    fence = []
    for i in range(22):
        x = -7.15 + .32 * i
        fence.append(b.box("picket", (.302, .084, 1.64), (x, 8.6, .82), timber, bevel=.012))
    for x in (-7.29, -4.88, -2.48, -.32):
        fence.append(b.box("post", (.14, .15, 1.81), (x, 8.57, .905), cap, bevel=.014))
    for z in (.33, 1.31):
        fence.append(b.box("rail", (7.05, .11, .12), (-3.78, 8.55, z), cap, bevel=.01))
    b.join("wall_fence", fence)

    bench = []
    for x in (-2.53, -1.33):
        for y in (2.55, 2.95):
            rear = y > 2.7
            h = .98 if rear else .47
            bench.append(b.box("upright", (.072, .074, h), (x, y, h / 2), bench_paint,
                               bevel=.012))
    for y in (2.56, 2.70, 2.84, 2.98):
        bench.append(b.box("seat slat", (1.56, .12, .058), (-1.93, y, .47), bench_paint,
                           bevel=.011))
    for z in (.69, .89):
        bench.append(b.box("back slat", (1.56, .056, .15), (-1.93, 2.945, z), bench_paint,
                           bevel=.012))
    b.join("garden_bench", bench)

    pot_x, pot_y = -.80, 7.25
    shrub = [
        b.cyl("planter", .32, .62, (pot_x, pot_y, .31), terracotta, r2=.47),
        b.cyl("rim", .48, .10, (pot_x, pot_y, .595), terracotta),
        b.cyl("soil", .431, .03, (pot_x, pot_y, .643), earth),
        b.cyl("stem", .071, .55, (pot_x, pot_y, .91), timber, r2=.045),
    ]
    rng = random.Random(29)
    for i in range(15):
        angle = i * 2.39996
        radius = rng.uniform(.17, .35)
        shrub.append(b.ball("foliage", rng.uniform(.19, .28),
                            (pot_x + radius * math.cos(angle), pot_y + radius * math.sin(angle),
                             rng.uniform(1.01, 1.44)), leaf))
    b.join("potted_shrub", shrub)

    cart_x, cart_y = 1.24, 1.03
    cart = [b.box("bed", (.68, 1.02, .07), (cart_x, cart_y, .484), cart_paint, bevel=.023)]
    for x in (-.33, .33):
        cart.append(b.box("side", (.055, 1.06, .25), (cart_x + x, cart_y, .62),
                          cart_paint, bevel=.02))
        handle = b.box("handle", (.058, .75, .055), (cart_x + x, cart_y + .78, .63),
                       steel, bevel=.012)
        handle.rotation_euler.x = .28
        cart.append(handle)
        for y in (-.32, .33):
            wheel = b.cyl("wheel", .198, .092, (cart_x + x, cart_y + y, .223), rubber)
            wheel.rotation_euler.y = math.pi / 2
            hub = b.cyl("hub", .082, .105, (cart_x + x, cart_y + y, .223), steel)
            hub.rotation_euler.y = math.pi / 2
            cart.extend((wheel, hub))
            cart.append(b.box("wheel bracket", (.042, .078, .26),
                              (cart_x + x, cart_y + y, .352), steel))
    for y in (-.51, .51):
        cart.append(b.box("end", (.64, .055, .25), (cart_x, cart_y + y, .62),
                          cart_paint, bevel=.017))
    b.join("garden_cart", cart)

    _daylight(b, (.56, .72, .95), .69, (1, .90, .73), 1.65, 34, -118)
    b.camera((2.10, -4.75, 1.66), (-.75, 5.30, 1.14), 57)
    return ["garden_cart", "garden_bench", "potted_shrub"]


def heldout_street(b):
    asphalt = b.material("Asphalt", (.128, .145, .16), kind="noise",
                         color2=(.17, .18, .19), scale=21)
    paving = b.material("Limestone paving", (.48, .44, .39), kind="checker",
                        color2=(.41, .38, .34), scale=2.2)
    stripe = b.material("Traffic paint", (.65, .59, .47))
    green = b.material("Sage stucco", (.275, .38, .34), kind="noise",
                       color2=(.34, .43, .38), scale=9)
    ochre = b.material("Ochre stucco", (.58, .35, .17), kind="noise",
                       color2=(.63, .42, .23), scale=8)
    rose = b.material("Rose masonry", (.49, .265, .23), kind="noise",
                      color2=(.55, .31, .27), scale=12)
    ivory = b.material("Ivory stucco", (.62, .56, .44), kind="noise",
                       color2=(.69, .62, .52), scale=10)
    fascia = b.material("Shopfront paint", (.09, .17, .21))
    glass = b.material("Shopfront glazing", (.11, .20, .24), .27, .22)
    cloth = b.material("Striped awning", (.56, .22, .12))
    slats = b.material("Oiled wood", (.40, .26, .15), kind="wood",
                       color2=(.49, .33, .20), scale=4)
    chalkboard = b.material("Slate", (.06, .084, .085), .86)
    letters = b.material("Chalk marks", (.70, .67, .58))
    paint = b.material("Van enamel", (.44, .58, .66), .32, .19)
    rubber = b.material("Tyres", (.035, .038, .042), .85)
    bumper = b.material("Bumpers and wheels", (.31, .34, .36), .32, .6)
    tail = b.material("Rear reflectors", (.65, .045, .025), .34)
    lamps = b.material("Headlamps", (.80, .75, .65), .28)

    b.box("ground", (46, 62, .12), (0, 20, -.06), asphalt)
    for side in (-1, 1):
        b.box("sidewalk_left" if side < 0 else "sidewalk_right",
              (1.86, 34, .16), (side * 4.73, 12, .08), paving, bevel=.022)
    b.join("ground_markings", [
        b.box("dash", (.105, 1.45, .009), (0, y, .0045), stripe, bevel=.006)
        for y in (1.1, 5.9, 10.7, 15.5, 20.3, 25.1)
    ])

    rng = random.Random(52)
    for name, x, y, width, depth, floors, facade, side in (
        ("corner", -7.62, 7.5, 3.9, 4.6, 2, green, 1),
        ("row", -7.48, 13.4, 3.65, 6.1, 3, ivory, 1),
        ("market", 7.72, 10.2, 4.1, 5.2, 2, ochre, -1),
        ("annex", 7.52, 16.5, 3.7, 6.35, 1, rose, -1),
        ("far_left", -7.63, 21.7, 3.9, 8.9, 2, rose, 1),
        ("far_right", 7.65, 24.0, 3.95, 7.9, 3, ivory, -1),
    ):
        b.building("building_" + name, x, y, width, depth, floors, facade, rng, side)

    shop = [b.box("painted frame", (.12, 3.65, 1.48), (-5.62, 7.37, .9), fascia)]
    for y in (6.19, 7.37, 8.55):
        shop.append(b.box("display glass", (.038, 1.04, 1.05), (-5.549, y, .91), glass,
                          bevel=.008))
    for i in range(12):
        panel = b.box("canopy panel", (.89, .307, .055), (-5.25, 5.69 + .308 * i, 1.53),
                      cloth if i % 2 == 0 else ivory, bevel=.008)
        panel.rotation_euler.y = .235
        shop.append(panel)
    b.join("building_shopfront", shop)

    van_x, van_y = 2.08, 6.4
    van = [
        b.box("lower body", (1.46, 2.7, .46), (van_x, van_y, .485), paint, bevel=.12),
        b.box("cargo body", (1.43, 1.79, .87), (van_x, van_y - .43, 1.12), paint, bevel=.102),
        b.box("cab glazing", (1.31, 1.03, .52), (van_x, van_y + .91, .972), glass, bevel=.12),
        b.box("cab roof", (1.39, 1.14, .095), (van_x, van_y + .87, 1.23), paint, bevel=.04),
        b.box("cargo seam", (.017, .017, .65), (van_x - .711, van_y + .08, 1.10), fascia),
    ]
    for y in (-1.326, 1.30):
        van.append(b.box("bumper", (1.43, .135, .105), (van_x, van_y + y, .345),
                         bumper, bevel=.034))
    for x in (-.55, .55):
        van.append(b.box("tail light", (.17, .042, .135), (van_x + x, van_y - 1.347, .592),
                         tail, bevel=.024))
        van.append(b.box("headlamp", (.235, .048, .144), (van_x + x, van_y + 1.342, .57),
                         lamps, bevel=.024))
    for x in (-.67, .67):
        for y in (-.845, .83):
            wheel = b.cyl("tyre", .256, .19, (van_x + x, van_y + y, .256), rubber)
            wheel.rotation_euler.y = math.pi / 2
            hub = b.cyl("hubcap", .135, .204, (van_x + x, van_y + y, .256), bumper)
            hub.rotation_euler.y = math.pi / 2
            van.extend((wheel, hub))
    b.join("delivery_van", van)

    sign_x, sign_y = -4.41, 5.80
    sign = []
    for side in (-1, 1):
        board = b.box("board", (.56, .063, .70), (sign_x, sign_y + side * .105, .57),
                      slats, bevel=.017)
        board.rotation_euler.x = side * .24
        sign.append(board)
        for x in (-.225, .225):
            leg = b.box("leg", (.060, .078, .76), (sign_x + x, sign_y + side * .113, .538),
                        slats, bevel=.009)
            leg.rotation_euler.x = side * .24
            sign.append(leg)
    menu = b.box("slate", (.478, .021, .585), (sign_x, sign_y - .14, .576),
                 chalkboard, bevel=.012)
    menu.rotation_euler.x = -.24
    sign.append(menu)
    for z, width in ((.76, .31), (.64, .23), (.56, .27), (.48, .19)):
        mark = b.box("chalk line", (width, .012, .015),
                     (sign_x, sign_y - .155 + (z - .576) * math.tan(.24), z), letters,
                     bevel=.004)
        mark.rotation_euler.x = -.24
        sign.append(mark)
    b.join("menu_board", sign)

    b.camera((1.75, -5.25, 1.77), (-1.55, 8.1, 1.47), 66)
    _daylight(b, (.54, .66, .86), .68, (1, .87, .70), 1.85, 40, -133)
    return ["delivery_van", "menu_board"]


SCENES = {
    "heldout_interior": heldout_interior,
    "heldout_yard": heldout_yard,
    "heldout_street": heldout_street,
}
