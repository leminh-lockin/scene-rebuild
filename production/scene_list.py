"""Hand-labelled production inventory, segmented by SAM 2.1 on CPU.

Run python -m production.scene_list [livingroom bedroom oldtown classroom barbershop] to regenerate.
Pass --check followed by scene directories to verify existing outputs without torch.
Coordinates are in original photo pixels. Boxes are xyxy with exclusive upper bounds.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

INPUT = Path(__file__).resolve().parents[1] / "inputs"
OUTPUT = Path(__file__).parent / "scenes"
REASON = "people are removed on purpose"
cv2.setNumThreads(1)


@dataclass(frozen=True)
class Prompt:
    id: str
    name: str
    kind: str
    box: tuple[int, int, int, int]
    points: tuple[tuple[int, int], ...]
    asset: str = ""


def predict(model, processor, photo, prompts):
    """Encode once, then issue one independent box + point query per object."""
    import torch

    with torch.inference_mode():
        inputs = processor(images=photo, return_tensors="pt")
        features = model.get_image_embeddings(inputs.pixel_values)
        for p in prompts:
            # Negative x in the annotation table means an exclusion click.
            if not 1 <= len(p.points) <= 4:
                raise ValueError(f"{p.id} needs one to four clicks")
            query = processor(
                original_sizes=inputs.original_sizes,
                input_boxes=[[list(p.box)]],
                input_points=[[[[abs(x), y] for x, y in p.points]]],
                input_labels=[[[int(x >= 0) for x, y in p.points]]],
                return_tensors="pt",
            )
            out = model(image_embeddings=features, input_points=query.input_points,
                        input_labels=query.input_labels, input_boxes=query.input_boxes,
                        multimask_output=False)
            yield p, cv2.resize(out.pred_masks[0, 0, 0].numpy(), photo.size)


def load_sam():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from transformers import Sam2Model, Sam2Processor
    from scenerebuild.perception.run import SAM

    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    options = dict(revision=SAM[1], local_files_only=True)
    return (Sam2Model.from_pretrained(SAM[0], **options).cpu().eval(),
            Sam2Processor.from_pretrained(SAM[0], **options))


# In front-to-back order where things overlap. The final field groups instances.
A, F, P, T, V = "architecture", "furniture", "prop", "flat", "plant"
LIVINGROOM = [
    Prompt("sofa_orange", "orange leather sofa", F, (13,429,599,847), ((237,612),(519,684),(209,464),(550,572))),
    Prompt("remote", "black TV remote", P, (984,470,1036,486), ((1011,477),)),
    Prompt("sofa_red", "red leather sofa", F, (854,370,1224,706), ((990,481),(931,598),(1050,437),(1166,498))),
    Prompt("box_green", "green tissue box on armchair", P, (272,416,308,441), ((290,429),)),
    Prompt("armchair_left", "brown leather armchair on left", F, (173,329,404,512), ((260,369),(220,416),(367,406),(322,469)), "armchair"),
    Prompt("armchair_right", "brown leather armchair on right", F, (384,309,571,476), ((446,345),(442,403),(537,371),(503,431)), "armchair"),
    Prompt("side_table", "low wooden table between armchairs", F, (389,420,444,483), ((414,441),(438,463),(-413,405))),
    Prompt("chair_white", "white slatted chair with metal frame", F, (0,401,140,598), ((55,425),(24,539),(128,433),(-78,488))),
    Prompt("stool", "square wooden footstool", F, (531,478,671,583), ((599,507),(605,560),(662,542),(-639,473))),
    Prompt("tube", "small tube beside books", P, (645,416,680,435), ((669,425),)),
    Prompt("books_left", "books stacked on left of coffee table", P, (614,391,676,438), ((634,416),(650,420))),
    Prompt("pen", "red pen on table", P, (708,437,731,451), ((718,444),)),
    Prompt("books_right", "books stacked on right of coffee table", P, (721,414,778,454), ((747,429),(741,445))),
    Prompt("books_low_left", "magazines on lower shelf", P, (630,470,709,506), ((667,488),(680,497))),
    Prompt("books_low_right", "books on lower shelf", P, (695,482,770,517), ((716,499),(721,506))),
    Prompt("coffee_table", "two-tier glass coffee table with gold and red legs", F, (580,411,823,545), ((690,436),(745,525),(621,472),(692,502))),
    Prompt("rug", "brown and black patterned rug", T, (467,462,884,598), ((534,509),(687,538),(817,529),(-824,592))),
    Prompt("mat", "striped mat beside rug", T, (755,531,881,627), ((835,596),(865,573),(-787,566))),
    Prompt("fan", "black pedestal fan", P, (554,220,637,445), ((588,258),(610,381),(600,437),(-580,388))),
    Prompt("stereo", "black portable stereo", P, (596,302,654,334), ((630,317),)),
    Prompt("stand_left", "black metal audio rack with glass shelves", F, (572,320,675,427), ((584,332),(579,382),(650,357),(-639,381))),
    Prompt("print", "large print behind audio rack", T, (599,340,656,407), ((624,381),(643,394),(637,346),(-629,358))),
    Prompt("tv", "wall-mounted flat screen TV", P, (765,196,905,296), ((837,241),(783,276))),
    Prompt("bottle", "red and white bottle", P, (782,310,800,346), ((791,332),)),
    Prompt("flowers", "vase of orange flowers", V, (761,285,804,345), ((780,299),(782,328))),
    Prompt("speaker_l", "left silver speaker", P, (778,369,802,406), ((789,387),(-810,395)), "speaker"),
    Prompt("speaker_r", "right silver speaker", P, (818,375,843,409), ((833,390),(-812,397)), "speaker"),
    Prompt("speaker_c", "horizontal centre speaker", P, (796,383,825,408), ((811,396),(-827,394))),
    Prompt("player", "silver disc player", P, (777,398,846,422), ((815,411),)),
    Prompt("receiver", "black media receiver", P, (790,419,842,446), ((815,432),)),
    Prompt("stand_tv", "glass TV stand with gold pillars", F, (745,329,892,462), ((827,342),(759,376),(854,407),(874,392))),
    Prompt("subwoofer", "silver subwoofer", P, (879,391,945,472), ((903,432),(932,417))),
    Prompt("box_red", "red and white box on floor", P, (918,426,959,475), ((932,453),(950,450))),
    Prompt("photo_1", "framed portrait left of TV stand", T, (692,370,731,421), ((710,395),), "photo_frame"),
    Prompt("photo_2", "framed portrait behind books", T, (731,382,781,430), ((750,400),(743,418),(-761,409)), "photo_frame"),
    Prompt("photo_3", "framed portrait by red sofa", T, (978,414,1015,462), ((995,440),), "photo_frame"),
    Prompt("photo_4", "framed portrait by door", T, (1198,444,1233,503), ((1215,474),), "photo_frame"),
    Prompt("wall_clock", "square wall clock", P, (824,30,874,91), ((845,65),)),
    Prompt("bulb", "hanging ceiling bulb and cord", P, (639,0,664,71), ((651,56),(651,21))),
    Prompt("curtain_left", "tied gold curtain on left", F, (0,0,183,466), ((89,55),(113,157),(129,270),(155,428)), "curtain_gold"),
    Prompt("curtain_center", "tied gold curtain in middle", F, (176,0,415,383), ((283,54),(318,172),(330,258),(341,355)), "curtain_gold"),
    Prompt("curtain_right", "tied gold curtain on right", F, (412,30,552,354), ((482,101),(472,168),(482,239),(493,310)), "curtain_gold"),
    Prompt("window_left", "left louvered window and frame", A, (0,0,220,350), ((63,218),(167,180),(24,78),(193,307)), "window_louver"),
    Prompt("window_center", "middle louvered window and frame", A, (242,46,405,325), ((286,226),(364,209),(359,301),(-328,236)), "window_louver"),
    Prompt("window_right", "right louvered window and frame", A, (425,56,545,311), ((454,210),(512,185),(514,279),(-482,237)), "window_louver"),
    Prompt("door_frame", "dark wood door and frame at right edge", A, (1230,81,1280,504), ((1267,390),(1251,473),(1275,203))),
    Prompt("outlet_left", "wall outlet behind audio rack", P, (577,338,603,357), ((586,348),), "outlet"),
    Prompt("outlet_right", "wall outlet beside TV", P, (943,365,972,386), ((957,376),), "outlet"),
    Prompt("cord_tv", "cables hanging from TV", P, (815,287,902,340), ((830,312),(892,315),(879,314),(-861,310))),
    Prompt("cord_power", "power lead to wall outlet", P, (865,358,957,401), ((883,382),(933,391),(949,386),(-918,375))),
    Prompt("ceiling", "panelled ceiling", A, (353,0,853,44), ((622,20),(513,9),(-618,66))),
    Prompt("wall_left", "window wall with skirting", A, (0,0,621,540), ((228,211),(583,172),(47,374),(-690,201))),
    Prompt("wall_tv", "TV wall with skirting", A, (614,0,1280,497), ((1013,186),(711,347),(852,312),(949,404))),
    Prompt("floor", "grey tiled floor", A, (0,389,1280,852), ((749,754),(434,497),(1211,661),(697,465))),
]

BEDROOM = [
    Prompt("footboard", "wooden footboard at foot of bed", F, (1059,625,1280,853), ((1210,788),(1148,789),(-1110,767))),
    Prompt("duvet_left", "white duvet on near side", F, (191,613,1140,853), ((317,767),(601,683),(934,801),(-909,664)), "duvet"),
    Prompt("duvet_right", "white duvet on far side", F, (533,520,1252,816), ((708,581),(949,661),(1140,695),(-619,704)), "duvet"),
    Prompt("pillow_lace", "small lace-trimmed cushion", F, (333,520,470,614), ((410,566),(355,551))),
    Prompt("pillow_left", "white pillow on near side", F, (46,578,452,792), ((185,691),(291,622),(161,753),(-331,735)), "pillow"),
    Prompt("pillow_right", "white pillow on far side", F, (439,493,740,627), ((557,541),(655,525),(550,581),(-722,586)), "pillow"),
    Prompt("mattress", "bed mattress and fitted white sheet", F, (5,568,1251,853), ((105,798),(492,607),(1204,711),(-359,782))),
    Prompt("bed_frame", "wooden bed frame with double panel headboard", F, (0,398,640,706), ((115,573),(503,485),(375,506),(-269,670))),
    Prompt("bedside_lamp", "bedside lamp with fluted brown shade", P, (682,435,740,505), ((713,462),(700,496),(-722,501))),
    Prompt("doily", "white doily on nightstand", T, (671,488,734,509), ((722,501),(685,500))),
    Prompt("bedside_table", "wooden bedside table", F, (640,476,831,536), ((755,510),(695,516),(802,522),(-852,501)), "nightstand"),
    Prompt("table_left", "edge of second bedside table", F, (0,687,55,853), ((11,724),(12,796),(-34,778),(-48,838)), "nightstand"),
    Prompt("chair", "wooden chair in front of dresser", F, (1051,443,1256,669), ((1085,466),(1095,524),(1169,597),(-1076,509))),
    Prompt("jug", "glazed brown jug with handle", P, (850,324,910,410), ((879,370),(886,337))),
    Prompt("jug_mat", "small mat under jug", T, (850,397,907,410), ((863,404),(895,404))),
    Prompt("glass_dish", "small lidded glass dish", P, (983,396,1023,426), ((1002,413),)),
    Prompt("runner", "white cloth on dresser", T, (884,400,1112,442), ((961,417),(1057,429))),
    Prompt("dresser", "wooden dresser with drawers", F, (796,393,1143,596), ((874,489),(993,520),(1119,445),(-1101,508))),
    Prompt("mirror", "rectangular wood-framed mirror", P, (906,143,1111,381), ((1012,251),(923,188))),
    Prompt("painting", "religious painting in gilt frame", T, (93,57,586,347), ((363,218),(130,244),(520,124))),
    Prompt("curtain", "patterned curtain and pelmet", F, (1117,13,1280,449), ((1160,126),(1152,386),(1234,34),(-1245,238))),
    Prompt("window", "bright window with sheer drape", A, (1188,28,1280,451), ((1238,151),(1226,396),(-1179,350))),
    Prompt("ceiling", "white bedroom ceiling", A, (423,0,1280,85), ((822,30),(1095,19),(-893,112))),
    Prompt("wall_bed", "plastered wall behind bed", A, (0,0,859,490), ((54,244),(679,310),(703,68),(-920,112))),
    Prompt("wall_window", "window wall behind dresser", A, (842,22,1280,652), ((975,105),(1175,505),(933,387),(-761,279))),
    Prompt("floor", "floor beside chair", A, (1242,631,1279,672), ((1260,650),(1253,656),(-1257,615),(-1241,643))),
]

# Exclusion masks participate in occlusion, but are never exported as assets.
OLDTOWN = [
    Prompt("planter_1", "smallest wooden planter with shrub", V, (507,628,591,733), ((545,651),(552,704)), "boxwood_planter"),
    Prompt("planter_2", "second wooden planter with shrub", V, (594,637,702,771), ((654,674),(645,732),(609,725)), "boxwood_planter"),
    Prompt("planter_3", "foreground wooden planter with shrub", V, (751,662,912,845), ((823,705),(801,792),(871,792)), "boxwood_planter"),
    Prompt("planter_4", "right wooden planter with shrub", V, (974,647,1129,835), ((1047,702),(1069,799),(1000,795)), "boxwood_planter"),
    Prompt("planter_left", "flower planter at left edge", V, (0,581,41,667), ((13,639),(11,615),(6,593),(-27,589))),
    Prompt("bicycle", "parked bicycle with yellow wheel sign", P, (451,581,498,662), ((473,609),(482,637),(461,642))),
    Prompt("seated", "person seated at left", "person", (5,562,57,638), ((25,582),(40,622))),
    Prompt("green", "pedestrian in a green jacket", "person", (96,557,135,646), ((114,591),(114,627))),
    Prompt("blue", "pedestrian in a blue jacket", "person", (226,559,275,682), ((250,600),(247,656))),
    Prompt("red", "pedestrian in red trousers", "person", (191,553,233,646), ((213,589),(210,624))),
    Prompt("orange", "pedestrian with a backpack", "person", (286,548,332,653), ((306,578),(310,629))),
    Prompt("group", "group outside the distant shops", "person", (321,548,370,655), ((342,581),(354,615),(340,636),(-303,601))),
    Prompt("couple", "two people under the striped awning", "person", (483,553,545,656), ((501,586),(525,603),(520,636),(-478,634))),
    Prompt("pedestrians_left", "people beside the gate", "person", (120,563,152,618), ((134,594),(143,595),(-142,579))),
    Prompt("pedestrian_far", "pedestrian in centre of distant street", "person", (147,580,165,618), ((156,601),)),
    Prompt("pedestrians_right", "people near the half-timbered house", "person", (163,577,198,617), ((172,601),(185,603),(-169,584))),
    Prompt("arch_people", "distant people through the archway", "person", (137,546,166,582), ((149,568),(159,560),(-153,555))),
    Prompt("pedestrian_shop", "partly hidden pedestrian by shops", "person", (318,571,343,629), ((332,596),(332,579),(-350,597))),
    Prompt("cars", "parked cars visible through arch", P, (137,544,182,569), ((169,554),(152,554),(-148,564))),
    Prompt("cafe_far", "distant cafe furniture below white awning", F, (267,581,303,618), ((281,600),(286,607),(-304,582))),
    Prompt("chairs_near", "near set of folded black iron cafe chairs and table", F, (821,649,1014,826), ((914,751),(938,730),(924,693),(-855,725)), "cafe_set"),
    Prompt("chairs_mid", "middle set of black iron cafe chairs and table", F, (676,632,891,788), ((726,710),(759,697),(764,668),(-823,711)), "cafe_set"),
    Prompt("chairs_far", "far set of black iron cafe chairs and table", F, (580,621,764,742), ((689,670),(709,653),(659,638),(-646,678)), "cafe_set"),
    Prompt("sunflowers", "row of flowers in shop window", V, (987,620,1063,666), ((1000,635),(1035,645),(1050,642))),
    Prompt("rack_right", "souvenir display by arched window", P, (766,550,824,652), ((799,584),(800,621))),
    Prompt("rack_center", "hanging shop display", P, (726,551,773,642), ((750,579),(748,617))),
    Prompt("rack_left", "shop display at corner of yellow house", P, (646,551,695,635), ((675,591),(686,607))),
    Prompt("awning_near", "red and white striped awning at right", F, (950,311,1280,465), ((1033,426),(1181,391),(1244,347),(1131,364)), "awning_striped"),
    Prompt("awning_mid", "red and white striped awning on yellow house", F, (441,461,676,536), ((566,502),(573,524),(650,472),(482,520)), "awning_striped"),
    Prompt("awning_far", "white shop awning in distance", F, (266,537,328,573), ((300,552),(281,563),(-308,559))),
    Prompt("lamp_near", "lit wall lantern at right edge", P, (1229,357,1280,431), ((1255,401),(1271,421),(-1269,354))),
    Prompt("lamp_main", "iron wall lantern on scrolling bracket", P, (782,237,898,385), ((814,280),(870,313),(882,378)), "wall_lantern"),
    Prompt("lamp_gate", "small lamp by half-timbered house", P, (256,538,267,561), ((261,548),(-261,538))),
    Prompt("lamp_left", "lantern beside tower", P, (98,431,141,487), ((124,455),(109,465),(-118,476)), "wall_lantern"),
    Prompt("lamps_far", "pair of wall lanterns down street", P, (376,475,430,527), ((387,493),(406,493),(-397,494))),
    Prompt("sculpture", "carved wall figure above arches", P, (729,411,765,487), ((749,442),(753,470))),
    Prompt("sign_near", "ornamental shop sign above near awning", T, (930,357,1014,450), ((956,403),(991,390))),
    Prompt("sign_red", "red shop sign above doorway", T, (817,410,883,450), ((844,433),)),
    Prompt("sign_yellow", "yellow hanging shop sign and bracket", T, (555,404,627,471), ((573,448),(594,418),(623,441),(-609,429))),
    Prompt("plaque", "narrow plaque on yellow facade", T, (632,410,654,470), ((641,434),)),
    Prompt("sign_gray", "brown sign on grey house", T, (451,486,482,513), ((466,499),)),
    Prompt("sign_black", "black hanging sign in distance", T, (285,521,312,552), ((298,536),(-296,547))),
    Prompt("sign_gilt", "gilded wrought iron trade sign", P, (309,460,379,533), ((341,510),(354,494),(331,488),(-366,476))),
    Prompt("sign_crown", "small gold hanging sign", P, (270,455,299,503), ((281,482),(287,487),(-291,465),(-291,495))),
    Prompt("road_sign", "no-stopping sign on left", T, (72,506,96,539), ((82,525),)),
    Prompt("sign_gate", "small oval sign beside tower", T, (114,495,134,514), ((123,506),)),
    Prompt("tower_clock", "clock on gate tower", T, (147,416,176,447), ((161,431),)),
    Prompt("flowers_high", "red window boxes on top storey", V, (344,313,437,362), ((356,332),(376,348),(421,338),(432,324)), "window_boxes"),
    Prompt("flowers_row", "row of red window boxes on upper windows", V, (333,390,381,427), ((352,409),(372,400)), "window_boxes"),
    Prompt("flowers_mid", "red window boxes over lanterns", V, (366,439,425,468), ((381,457),(412,452)), "window_boxes"),
    Prompt("flowers_low", "red window boxes at street level", V, (356,560,431,600), ((371,583),(405,572),(421,577)), "window_boxes"),
    Prompt("gate_tower", "stone gate tower with arch and red roof", A, (115,278,210,594), ((156,310),(165,359),(163,474),(-158,547))),
    Prompt("house_peach", "peach townhouse with arched shop windows", A, (661,0,1280,793), ((803,147),(1171,536),(989,506),(740,520))),
    Prompt("house_yellow", "yellow gabled house with tiled roof and shopfront", A, (493,0,727,670), ((600,192),(652,64),(605,572),(-481,360))),
    Prompt("house_gray", "grey gabled house with red tiled roof", A, (419,193,518,646), ((472,312),(489,247),(466,442),(445,579))),
    Prompt("house_left", "ochre house on left side of street", A, (0,132,125,620), ((53,328),(37,198),(31,543),(97,507))),
    Prompt("houses_far", "distant row of houses and half-timbered gable", A, (106,172,453,632), ((348,443),(225,517),(401,274),(-156,480))),
    Prompt("sky", "overcast sky", T, (0,0,560,454), ((199,164),(459,62),(245,383),(-152,391))),
    Prompt("ground", "cobblestone street and stone pavements", A, (0,556,1280,850), ((259,768),(58,771),(1178,811),(166,579))),
]

# The classroom's interlocking desk-chairs, thin tubes and straight-edged
# architecture are outlined by hand; SAM merges neighbouring chairs there.
# Occluders come first below, so an outline only needs its unoccluded edges.
def poly(*xy):
    return ("poly", 0, xy)


def hole(*xy):
    return ("hole", 0, xy)


def line(width, *xy):
    return ("line", width, xy)


def ellipse(cx, cy, rx, ry):
    return ("poly", 0, tuple(map(tuple, cv2.ellipse2Poly((cx, cy), (rx, ry), 0, 0, 360, 5).tolist())))


def draw_shapes(size, shapes):
    mask = np.zeros(size[::-1], np.uint8)
    for op, width, xy in shapes:
        pts = np.array(xy, np.int32)
        if op == "line":
            cv2.polylines(mask, [pts], False, 1, width)
        else:
            cv2.fillPoly(mask, [pts], int(op == "poly"))
    return mask.astype(bool)


CLASSROOM = []
SHAPES = {}


def add(id, name, kind, points, *shapes, asset="", box=None):
    """Add a classroom object; with shapes it is drawn, otherwise SAM prompted."""
    if shapes:
        SHAPES[id] = shapes
        x, y, w, h = cv2.boundingRect(draw_shapes((1280, 720), shapes).astype(np.uint8))
        box = (x, y, x+w, y+h)
    CLASSROOM.append(Prompt(id, name, kind, box, points, asset))


def desk_chair(id, where, points, *shapes):
    add(id, f"tablet-arm desk-chair, {where}", F, points, *shapes, asset="desk_chair")


# Hanging lamps (globe from SAM, rod and ceiling rose added in refine).
add("lamp_front_left", "hanging ceiling lamp, front left", P, ((168,102),), asset="ceiling_lamp", box=(119,74,218,128))
add("lamp_front_right", "hanging ceiling lamp, front right", P, ((742,52),), asset="ceiling_lamp", box=(692,22,791,85))
add("lamp_back_left", "hanging ceiling lamp, back left", P, ((395,184),), asset="ceiling_lamp", box=(362,166,429,203))
add("lamp_back_right", "hanging ceiling lamp, back right", P, ((796,162),), asset="ceiling_lamp", box=(763,145,830,183))

# Right-hand column, nearest first.
desk_chair("desk_chair_r1", "right column 1", ((900,700),(930,630)),
    poly((624,720),(625,685),(634,671),(660,667),(900,674),(1150,688),(1192,695),(1200,706),(1200,720)),
    poly((736,650),(746,602),(765,589),(807,587),(1007,593),(1053,598),(1085,624),(1148,690),(940,686),(773,671),(740,661)))
desk_chair("desk_chair_r2", "right column 2", ((840,550),(1080,550)),
    poly((816,496),(826,492),(1038,497),(1050,505),(1052,600),(816,600)),
    poly((1048,509),(1077,510),(1088,517),(1115,569),(1114,585),(1101,589),(1048,586)),
    line(6,(1076,590),(1083,601),(1084,626)), line(6,(1062,614),(1080,603)))
desk_chair("desk_chair_r3", "right column 3", ((890,470),(1000,470)),
    poly((872,456),(879,452),(1019,454),(1024,461),(1024,500),(872,500)),
    poly((847,468),(873,466),(873,493),(858,490),(848,478)),
    poly((1020,465),(1034,466),(1034,476),(1020,478)))
desk_chair("desk_chair_r4", "right column 4", ((960,440),),
    poly((900,435),(905,431),(1011,433),(1015,438),(1015,456),(900,456)))
desk_chair("desk_chair_r5", "right column 5", ((880,440),),
    poly((856,422),(861,417),(941,418),(945,423),(945,505),(856,505)))

# Left front desk, then the middle column.
desk_chair("desk_chair_left_front", "left edge front (tablet and legs)", ((130,575),(174,665)),
    poly((0,556),(70,545),(160,542),(255,545),(272,549),(274,566),(262,576),(180,624),(100,662),(50,681),(10,686),(0,685)),
    hole((0,614),(55,615),(78,614),(42,628),(0,646)),
    line(11,(172,622),(178,650),(175,685),(166,720)), line(7,(103,656),(101,720)),
    line(4,(0,706),(50,692),(100,671)), line(4,(0,683),(60,681),(90,690),(101,708)),
    line(7,(207,696),(195,720)), line(5,(174,678),(190,692),(215,688),(228,678)))
desk_chair("desk_chair_m1", "middle column 1", ((200,490),(330,645),(480,505)),
    poly((162,477),(168,474),(327,476),(332,481),(337,601),(332,607),(170,610)),
    poly((197,655),(240,636),(313,611),(400,615),(477,620),(455,637),(392,675),(362,678),(300,674),(197,661)),
    poly((331,502),(397,487),(437,486),(519,491),(523,497),(521,504),(468,532),(415,551),(385,552),(379,544),(381,537),(394,533),(423,518),(331,517)),
    line(10,(185,537),(196,511),(219,499),(252,502),(279,522),(294,560),(316,625),(329,677),(345,692),(365,690)),
    line(7,(300,576),(340,571),(380,561),(410,551)),
    line(8,(462,530),(474,546),(475,562),(468,625),(458,646),(408,673),(386,684)),
    line(7,(321,682),(317,720)), line(8,(388,683),(373,720)),
    line(7,(458,640),(478,672),(482,720)), line(5,(428,657),(418,720)))
desk_chair("desk_chair_m2", "middle column 2", ((440,460),(520,575),(590,485)),
    poly((429,446),(434,443),(556,446),(561,451),(563,537),(430,538)),
    poly((440,581),(479,556),(540,553),(607,558),(605,566),(584,588),(520,592),(473,592),(443,587)),
    poly((558,461),(629,462),(632,470),(614,495),(603,499),(576,498),(573,491),(583,478),(558,477)),
    line(8,(452,492),(466,468),(489,460),(513,466),(530,486),(541,520),(551,560),(563,594)),
    line(5,(540,512),(572,509),(595,501)), line(6,(609,493),(615,510),(612,558),(599,573),(566,600)),
    line(6,(573,590),(577,643),(584,720)), line(5,(597,574),(607,627),(617,720)),
    line(5,(513,592),(497,680),(493,693)), line(4,(481,590),(469,662)),
    line(3,(473,676),(523,693),(608,677)), line(3,(515,622),(600,612)))
desk_chair("desk_chair_m3", "middle column 3", ((525,435),(650,452)),
    poly((512,428),(517,425),(602,427),(607,432),(608,525),(512,525)),
    poly((558,518),(663,519),(653,528),(624,543),(558,541)),
    poly((605,443),(686,443),(689,449),(686,453),(640,469),(632,470),(629,462),(633,459),(605,459)),
    line(4,(663,465),(669,495),(663,520)), line(5,(655,528),(667,577),(674,660)),
    line(4,(623,542),(620,593),(627,676)), line(3,(607,590),(670,582)), line(3,(622,620),(671,616)))
desk_chair("desk_chair_m4", "middle column 4", ((590,420),(690,440)),
    poly((585,418),(590,415),(661,417),(665,421),(666,470),(585,470)),
    poly((662,431),(709,433),(712,438),(691,450),(679,452),(662,448)),
    poly((600,492),(697,494),(672,508),(600,508)),
    line(4,(697,450),(700,470),(693,498)), line(4,(690,503),(702,606)), line(4,(674,508),(682,638)))

# Left-hand chairs, nearest first.
desk_chair("desk_chair_l_edge", "arm only, at the left frame edge", ((20,488),),
    poly((0,477),(47,477),(51,483),(48,490),(0,499)))
desk_chair("desk_chair_l1", "left row 1", ((30,445),(200,465)),
    poly((0,438),(73,437),(80,445),(84,515),(76,519),(0,519)),
    poly((100,465),(146,454),(185,452),(251,455),(251,461),(163,485),(124,487),(119,481),(121,478),(158,468),(100,470)),
    poly((0,548),(100,535),(172,545),(172,560),(0,566)),
    line(7,(37,460),(50,476),(61,506),(72,545)), line(5,(57,497),(82,496),(105,492),(140,486)),
    line(5,(42,518),(37,550)), line(5,(122,486),(108,505),(118,545)), line(4,(108,505),(100,536)))
desk_chair("desk_chair_l2", "left row 2", ((260,455),(362,440)),
    poly((325,413),(330,410),(383,411),(388,416),(390,461),(327,461)),
    poly((268,445),(328,438),(357,439),(382,441),(382,447),(325,456),(266,461),(250,464),(250,455),(297,449),(269,449)),
    poly((333,486),(375,479),(429,484),(424,491),(350,496)),
    line(5,(368,427),(376,447),(387,488)), line(4,(380,448),(415,444)), line(4,(347,461),(342,488)),
    line(5,(324,455),(329,468),(323,484)), line(3,(214,470),(250,463),(300,455)), line(4,(424,470),(428,485)))
desk_chair("desk_chair_l3", "left row 3", ((168,427),),
    poly((159,422),(164,420),(208,422),(212,427),(214,460),(160,460)))
desk_chair("desk_chair_l5", "far left", ((8,428),(100,441)),
    poly((0,418),(13,418),(18,423),(18,439),(0,439)),
    poly((62,437),(95,433),(140,433),(150,436),(148,440),(80,452),(62,452)))
desk_chair("desk_chair_l4", "left row 4", ((102,420),(240,430)),
    poly((96,412),(101,409),(152,410),(156,414),(158,460),(97,460)),
    poly((209,424),(263,424),(263,429),(214,437),(209,437)),
    line(4,(214,436),(228,444),(231,455),(228,472)))

add("chair_back_corner", "brown wooden chair at the back left", F, ((368,401),),
    poly((342,395),(349,391),(390,393),(394,398),(395,425),(343,425)),
    poly((358,446),(430,446),(430,461),(358,461)), line(3,(350,424),(352,480)), line(3,(422,461),(424,490)))

add("books_desk", "books on the teacher's desk", P, ((772,409),),
    poly((741,413),(752,406),(793,406),(793,412),(804,413),(804,418),(741,418)))
add("boxes_desk", "small white boxes on the teacher's desk", P, ((824,415),),
    poly((810,400),(827,400),(827,409),(833,410),(833,420),(815,420),(815,411),(810,409)))
add("teacher_desk", "wooden teacher's desk", F, ((765,480),(850,450)),
    poly((727,418),(752,416),(975,418),(979,424),(977,428),(966,430),(966,548),(737,547),(735,427),(727,424)),
    line(4,(740,545),(741,558)))
add("teacher_chair", "teacher's chair behind the desk", F, ((920,407),),
    poly((889,403),(895,398),(920,397),(950,398),(955,403),(954,421),(889,421)))

add("coat_bag", "brown leather satchel on the coat stand", P, ((500,348),), box=(480,326,523,363))
add("coat", "brown coat on the coat stand", P, ((473,370),), box=(459,290,498,402))
add("coat_stand", "dark wooden coat stand", F, ((493,420),),
    line(7,(492,292),(494,380),(493,443)), ellipse(492,295,5,6))

add("clock", "round wall clock", P, ((680,178),), ellipse(691,187,22,22))
add("number_board_1", "number board 1-5", T, ((610,192),), poly((604,182),(655,180),(656,202),(604,204)))
add("number_board_2", "number board 6-10", T, ((736,187),), poly((728,176),(789,174),(789,196),(728,197)))
add("alphabet_short", "alphabet strip Aa Bb", T, ((436,232),), poly((431,220),(480,219),(480,243),(432,244)),
    asset="alphabet_strip")
add("alphabet_long", "alphabet strip Cc to Zz", T, ((730,224),), poly((484,221),(974,200),(975,226),(485,244)),
    asset="alphabet_strip")
add("screen_roll", "rolled-up projector screen above the blackboard", P, ((700,250),),
    poly((517,254),(523,250),(845,240),(849,242),(849,252),(521,262),(517,261)))
add("blackboard", "framed blackboard with chalk writing", T, ((600,300),),
    poly((540,267),(831,262),(832,419),(540,418)))
add("cork_board_right", "cork board with papers, right", T, ((900,340),),
    poly((858,242),(1032,240),(1033,355),(859,355)))
add("cork_board_left", "cork board with papers, left wall", T, ((40,300),),
    poly((0,195),(87,211),(86,351),(0,351)))
add("map", "wall map of Europe", T, ((380,300),), poly((327,234),(431,232),(432,353),(326,353)))
add("light_switch", "light switch beside the door", P, ((123,336),), poly((113,328),(134,329),(134,345),(113,344)))
add("door", "open door with frame and transom", A, ((190,300),(235,350),(200,200)),
    poly((150,155),(257,186),(261,300),(262,500),(156,521),(155,300)))

add("vent_front", "round ceiling vent", P, ((523,26),), ellipse(523,26,49,17), asset="ceiling_vent")
add("vent_right", "ceiling vent, right", P, ((910,100),), ellipse(909,100,30,7), asset="ceiling_vent")
add("vent_back", "ceiling vent, back left", P, ((376,135),), ellipse(376,136,21,6), asset="ceiling_vent")
add("pipes_left", "ceiling pipes over the left wall", P, ((180,67),(268,125)),
    poly((78,29),(108,30),(255,90),(270,96),(277,108),(279,135),(292,140),(294,147),(273,148),(262,141),(254,130),(251,110),(240,101),(78,38)),
    poly((0,31),(30,37),(38,43),(36,50),(0,53)))
add("pipes_back", "ceiling pipes at the back left corner", P, ((335,138),),
    poly((322,134),(342,135),(427,170),(424,177),(400,171),(322,141)))
add("pipes_right", "ceiling pipes by the windows", P, ((995,60),),
    poly((981,0),(1027,0),(1014,40),(1013,98),(996,134),(958,134),(973,95),(976,40)))
add("radiator_pipe", "radiator supply pipe at bottom right", P, ((1214,708),),
    poly((1204,678),(1220,678),(1224,686),(1224,720),(1204,720)))
add("radiator_far", "cast iron radiator, far", F, ((1085,500),),
    poly((1041,434),(1065,434),(1108,447),(1108,565),(1041,545)), asset="radiator")
add("radiator_near", "cast iron radiator, near", F, ((1180,560),),
    poly((1107,464),(1150,466),(1238,495),(1240,705),(1195,716),(1108,640)), asset="radiator")

add("blind_1", "venetian blind, far window", P, ((1070,200),),
    poly((1048,150),(1090,104),(1090,292),(1048,286)), asset="venetian_blind")
add("blind_2", "venetian blind, middle window", P, ((1120,180),),
    poly((1098,69),(1140,29),(1143,0),(1184,0),(1184,120),(1166,130),(1166,315),(1145,318),(1143,292),(1098,296)),
    asset="venetian_blind")
add("blind_3", "venetian blind, near window", P, ((1240,120),),
    poly((1208,30),(1240,0),(1280,0),(1280,215),(1210,250)), asset="venetian_blind")
add("window_1", "tall window, far", A, ((1065,340),),
    poly((1046,135),(1090,101),(1091,398),(1046,390)), asset="window")
add("window_2", "tall window, middle", A, ((1130,360),),
    poly((1097,68),(1165,0),(1185,0),(1184,409),(1097,397)), asset="window")
add("window_3", "tall window, near", A, ((1245,330),),
    poly((1204,25),(1232,0),(1280,0),(1280,429),(1204,412)), asset="window")

add("ceiling", "plaster ceiling with beam and cornice", A, ((600,100),(350,40),(850,30)),
    poly((0,0),(1131,0),(1041,135),(800,143),(483,158),(432,155),(325,177),(215,143),(172,147),
         (150,142),(149,130),(0,62)))
add("wall_right", "window wall with panelling and pilasters", A, ((1190,200),(1150,440)),
    poly((1131,0),(1280,0),(1280,720),(1200,720),(1043,505),(1041,135)))
add("wall_left", "left wall with panelling", A, ((60,150),(60,380),(295,300)),
    poly((0,62),(150,130),(326,177),(326,479),(156,512),(0,553)))
add("wall_back", "back wall with pilaster and panelling", A, ((600,160),(1000,390),(455,180)),
    poly((325,177),(432,155),(483,158),(800,143),(1041,135),(1043,505),(730,497),(430,490),(325,478)))
add("floor", "wooden plank floor", A, ((690,650),(300,700)),
    poly((0,552),(156,510),(325,477),(430,489),(730,496),(1043,503),(1200,720),(0,720)))


# The barbershop: flat and straight-edged things are outlined by hand, soft or
# curved ones come from SAM. Listed front to back, so an outline only needs its
# unoccluded edges.
BARBERSHOP = []
BAR_SHAPES = {}


def bar(id, name, kind, points, *shapes, asset="", box=None):
    """Add a barbershop object; with shapes it is drawn, otherwise SAM prompted."""
    if shapes:
        BAR_SHAPES[id] = shapes
        x, y, w, h = cv2.boundingRect(draw_shapes((1280, 536), shapes).astype(np.uint8))
        box = (x, y, x+w, y+h)
    BARBERSHOP.append(Prompt(id, name, kind, box, points, asset))


def rect(x0, y0, x1, y1):
    return poly((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def chair_part(*xy, width=0):
    """Barber chair outlines were traced on a 4x crop with origin (320, 268)."""
    pts = tuple((round(320 + u/4), round(268 + v/4)) for u, v in xy)
    return line(width, *pts) if width else poly(*pts)


def picture(id, name, point, *xy, asset=""):
    bar(id, name, T, (point,), poly(*xy), asset=asset)


# Things hanging in front of the walls.
bar("tube_lamp", "brass and glass tube lamp on the ceiling", P, ((1000,15),),
    poly((741,0),(1236,0),(1254,8),(1255,30),(1232,49),(1194,56),(1160,49),(900,23),(792,17),(750,13)))
bar("lamp_hanging_front", "hanging stained-glass lamp, front", P, ((300,125),),
    poly((292,89),(303,89),(312,94),(327,102),(338,118),(347,141),(343,147),(325,153),(295,154),
         (272,149),(258,143),(266,131),(271,112),(281,98)),
    line(4,(296,0),(296,90)), asset="stained_glass_lamp")
bar("lamp_hanging_back", "hanging stained-glass lamp, back", P, ((369,180),),
    poly((365,161),(374,161),(381,169),(388,188),(380,192),(360,193),(350,188),(357,170)),
    line(2,(369,118),(369,162)), asset="stained_glass_lamp")
bar("fan_ceiling", "black caged ceiling fan", P, ((390,95),),
    poly((378,63),(388,63),(389,77),(397,79),(415,74),(428,81),(430,91),(423,101),(412,105),
         (405,116),(388,126),(374,126),(367,118),(367,103),(374,97),(370,91),(371,83),(379,79)))
bar("spotlight", "small ceiling spotlight", P, ((431,148),),
    poly((420,141),(427,137),(436,139),(442,148),(444,159),(434,156),(424,153)))
bar("barber_pole", "striped barber pole on the right wall", P, ((948,180),),
    ellipse(948,113,8,9),
    poly((943,121),(954,121),(953,129),(956,135),(956,245),(953,252),(956,258),(955,268),(951,276),
         (942,275),(939,262),(942,249),(939,243),(939,135),(943,128)),
    line(3,(952,258),(968,260)))
bar("barber_pole_small", "small barber pole on the back wall", P, ((409,215),),
    poly((407,179),(411,179),(413,188),(413,245),(411,250),(407,249),(405,242),(406,187)))
bar("lamp_wall_right", "frosted globe wall lamp on the right", P, ((1086,175),),
    ellipse(1088,179,31,27),
    line(6,(1083,199),(1081,214),(1092,228),(1106,233),(1117,226),(1124,212),(1125,142)),
    ellipse(1132,158,9,18))
bar("lamp_wall_mid", "globe wall lamp beside the picture board", P, ((745,206),),
    ellipse(746,207,12,11), line(3,(745,217),(749,228),(757,232),(766,226),(769,190)),
    ellipse(769,193,3,7))

# Front right: sales counter, papers, register.
bar("newspapers", "open newspaper and magazines on the counter", P, ((1080,475),),
    poly((998,466),(1062,443),(1085,446),(1135,462),(1210,473),(1207,492),(1180,507),(1140,514),
         (1166,524),(1162,528),(1080,523),(1068,526),(1045,520),(989,488),(1040,480)))
bar("cash_register", "ornate antique cash register", P, ((1130,400),),
    poly((1081,305),(1108,304),(1180,303),(1189,307),(1188,333),(1214,338),(1238,355),(1248,375),
         (1255,382),(1280,384),(1280,490),(1258,505),(1205,507),(1200,486),(1080,441)))
bar("display_counter", "glass-topped wooden display counter", F, ((850,510),(1230,520)),
    poly((727,483),(850,466),(960,455),(1062,440),(1085,441),(1205,470),(1280,480),(1280,536),
         (762,536),(729,503)))

# Right wall furniture.
bar("bottles_shelf_right", "bottles and jars on the small shelves", P, ((1172,238),(1172,185)),
    poly((1166,161),(1178,158),(1189,164),(1189,196),(1165,196)),
    poly((1157,228),(1184,227),(1184,252),(1157,252)),
    poly((1159,269),(1186,268),(1186,304),(1159,304)))
bar("shelf_right", "small wooden wall shelves beside the cabinet", F, ((1160,258),),
    poly((1148,196),(1190,196),(1190,208),(1148,208)), poly((1147,252),(1190,252),(1190,263),(1147,263)), poly((1165,208),(1178,208),(1175,252),(1168,252)),
    line(3,(1150,208),(1150,305)))
bar("bottles_cabinet_right", "bottles and tins in the right cabinet", P, ((1250,345),(1265,295)),
    poly((1228,325),(1240,312),(1280,315),(1280,375),(1228,368)),
    poly((1249,289),(1280,283),(1280,310),(1249,308)))
bar("cabinet_right", "tall wooden cabinet with arched top", F, ((1215,230),(1262,140)),
    poly((1184,158),(1204,156),(1208,140),(1222,118),(1246,103),(1246,96),(1280,93),(1280,460),
         (1200,450),(1197,300),(1189,260),(1184,190)))
bar("chair_brown", "brown upholstered armchair with wooden arms", F, ((850,450),(930,380)),
    box=(806,338,957,505))
bar("towel_right_1", "hand towel on the right wall, left", P, ((830,355),),
    poly((833,319),(838,322),(842,345),(841,362),(838,368),(840,392),(832,395),(827,385),(820,390),
         (822,365),(828,340)), asset="wall_towel")
bar("towel_right_2", "hand towel on the right wall, right", P, ((866,360),),
    poly((868,325),(873,328),(877,350),(880,370),(876,388),(877,402),(866,405),(862,398),(851,394),
         (855,372),(862,345)), asset="wall_towel")
bar("cart_items", "bottle and green box on the trolley", P, ((745,393),),
    poly((723,383),(767,382),(769,386),(780,387),(786,392),(798,394),(798,404),(723,405)))
bar("trolley", "metal barber trolley with trays", F, ((750,430),(750,462)),
    poly((684,389),(700,386),(808,386),(815,392),(815,418),(813,420),(810,500),(790,536),(688,536),
         (684,420)))
bar("broom", "long-handled broom leaning on the wall", P, ((789,320),),
    line(4,(802,252),(772,388)))

# Far right: chest, ornament, radiator and book shelf.
bar("statue", "golden cartoon figurine on the chest", P, ((722,250),(724,278)), box=(706,239,743,291))
bar("cup_chest", "white cup on the chest", P, ((706,280),),
    poly((702,275),(712,275),(711,287),(703,287)))
bar("chest_drawers", "wooden chest with many small drawers", F, ((745,340),(695,320)),
    poly((682,287),(700,285),(755,291),(758,294),(756,388),(736,391),(725,381),(686,371),(683,340)))
bar("towel_rail", "white towel rail stand", F, ((668,340),),
    line(3,(668,308),(668,373)), line(3,(668,310),(683,314)), line(2,(682,314),(682,378)),
    line(2,(668,362),(683,366)))
bar("radiator", "cast iron radiator", F, ((656,320),),
    poly((648,291),(653,286),(678,287),(683,292),(683,368),(672,368),(650,353),(647,340)))
bar("shelf_books", "wall shelf with books and papers", P, ((690,246),(687,227)),
    poly((669,217),(681,215),(697,218),(697,230),(701,232),(701,240),(704,241),(702,252),(702,272),
         (680,270),(670,250),(667,240),(669,238)))

# Pictures on the right wall, mostly left to right.
picture("frames_far_cluster", "cluster of small frames near the door", (681,195),
        (662,181),(678,178),(691,188),(698,181),(713,177),(713,210),(698,214),(663,208))
picture("poster_red_tall", "tall red poster", (720,170), (714,154),(727,151),(727,196),(714,198))
picture("sign_cream", "cream enamel sign", (736,180), (728,167),(745,163),(746,193),(728,197))
picture("frame_news_top", "framed news sheet, high", (755,165), (746,147),(763,143),(764,190),(747,192))
picture("frame_tiny", "tiny framed card", (767,175), (764,165),(772,163),(772,186),(764,187))
picture("frame_building", "framed photo of a building", (790,160), (779,146),(798,141),(800,182),(781,185))
picture("poster_tan", "tall tan certificate", (815,145), (804,119),(825,113),(827,173),(806,176))
picture("portrait_small", "small black and white portrait", (839,155), (831,136),(847,133),(847,173),(831,175))
picture("photo_shop_1", "black and white shop photo, left", (865,150), (852,134),(879,130),(880,169),(853,172))
picture("photo_shop_2", "black and white shop photo, right", (905,145), (889,121),(920,116),(920,170),(889,173))
picture("frame_small_high", "small dark framed photo", (860,112), (849,103),(869,96),(871,128),(850,133))
picture("frame_moonlight_high", "framed Moonlight label, high", (890,100), (872,89),(909,80),(910,118),(873,126))
picture("frame_label_blue", "framed label by the barber pole", (962,90), (935,80),(968,70),(970,128),(937,131))
picture("plaque_mustache", "wooden moustache plaque", (791,205),
        (779,198),(785,192),(798,193),(803,203),(798,216),(784,217),(779,209))
picture("portrait_mid", "framed moustached portrait", (818,205), (805,183),(831,180),(830,229),(806,230))
picture("portrait_large", "large framed portrait", (855,215), (835,177),(873,173),(875,262),(834,256))
picture("poster_shave", "framed shaving advertisement", (897,200), (881,175),(913,173),(913,235),(881,235))
picture("picture_behind_pole", "framed picture behind the barber pole", (932,180),
        (925,149),(968,141),(968,221),(925,221))
picture("frame_note", "small framed note", (790,235), (780,226),(800,224),(800,245),(780,247))
picture("frame_news_low", "framed newspaper cutting, lower left", (790,270),
        (779,251),(800,256),(798,297),(778,291))
picture("frame_article", "framed magazine article", (818,265), (801,246),(831,246),(831,288),(802,285))
picture("frame_tall_mid", "framed drawing beside the chest", (768,262), (760,243),(777,245),(777,283),(760,280))
picture("frames_by_lamp", "two small frames beside the picture board", (707,243),
        (702,232),(713,233),(714,274),(703,273))
picture("picture_board", "large framed board behind the wall lamp", (728,240),
        (715,197),(760,194),(760,262),(715,252))
picture("photo_low_1", "small photo above the towels, left", (845,285), (833,266),(857,268),(857,305),(833,301))
picture("photo_low_2", "small photo above the towels, right", (868,290), (858,271),(878,272),(878,307),(858,304))
picture("photo_bus", "framed photo of a vehicle", (897,265), (879,243),(913,243),(913,290),(879,287))
picture("frame_newspaper", "framed newspaper page", (928,250), (918,229),(952,228),(953,284),(919,280))
picture("frame_moonlight_low", "framed Moonlight label, low", (940,305), (920,285),(964,288),(963,329),(920,321))
picture("caricatures", "framed set of four caricatures", (1010,200), (971,139),(1064,124),(1067,268),(972,265))
picture("portrait_writer", "framed photo of a man with glasses", (995,100),
        (972,70),(1019,58),(1021,128),(973,135))
picture("plaque_brown", "brown engraved plaque", (1046,90), (1027,69),(1063,58),(1066,113),(1029,122))
picture("poster_teal", "teal framed poster", (1100,100), (1073,56),(1126,47),(1127,136),(1073,143))
picture("frame_blue_1948", "blue framed print dated 1948", (1200,70),
        (1174,45),(1244,40),(1245,70),(1175,82))
picture("painting_landscape", "framed landscape painting", (1200,115),
        (1165,101),(1247,81),(1248,128),(1166,145))
picture("frame_edge", "frame at the top right edge", (1275,40), (1267,0),(1280,0),(1280,80),(1267,82))
picture("photo_ship", "framed photo of a ship", (1020,305), (982,276),(1067,283),(1066,340),(983,324))
picture("sign_witloff", "framed Witloff sign", (1100,270), (1086,246),(1150,244),(1150,335),(1086,332))

# Back wall and the pillar side.
picture("frames_over_window", "row of small frames above the window", (447,173),
        (423,164),(448,164),(448,166),(533,166),(533,183),(423,183))
picture("frames_back_left", "frames on the back wall left of the window", (385,240),
        (363,181),(380,180),(399,185),(399,211),(404,213),(404,260),(397,262),(397,276),(381,276),
        (381,262),(366,255))
bar("sign_closed", "Closed sign in the window", T, ((527,249),), rect(516,242,539,257))
bar("window", "window with venetian blind", A, ((480,215),(430,260)),
    poly((412,182),(546,182),(548,276),(411,278)))
picture("frame_moonlight_left", "framed Moonlight label by the front lamp", (312,170),
        (288,155),(337,155),(337,185),(288,185))
picture("certificate_left", "framed certificate on the left wall", (329,220),
        (315,203),(344,203),(344,238),(315,238))
picture("frame_small_left", "small frame on the left wall", (333,264), (322,251),(345,251),(345,278),(322,278))

# Waiting corner.
bar("towel_left", "white towel hanging at the end of the counter", P, ((374,340),),
    poly((368,304),(372,303),(376,315),(380,335),(384,350),(387,365),(385,370),(377,379),(372,370),
         (369,345),(367,320)))
bar("side_table", "round wooden side table", F, ((514,342),), box=(484,327,526,380))

# Barber chairs, nearest first.
bar("barber_chair_1", "red barber chair, front", F, ((420,478),(420,438),(498,430)),
    chair_part((690,300),(715,270),(742,285),(755,330),(752,372),(712,385),(694,365)),
    chair_part((745,335),(765,355),(780,385),(780,425),(755,445),(748,420),(765,395)),
    chair_part((672,440),(695,408),(725,405),(755,430),(760,480),(748,650),(735,860),(690,862),(660,815),
               (648,760),(655,600)),
    chair_part((165,850),(190,815),(232,798),(535,778),(565,795),(570,850),(545,868),(232,895),(175,900)),
    chair_part((215,685),(240,660),(268,650),(525,640),(555,660),(550,700),(268,730),(222,728)),
    chair_part((232,890),(545,860),(665,840),(690,880),(690,915),(708,940),(712,1000),(640,1040),
               (625,1072),(195,1072),(205,985),(240,955)),
    chair_part((520,882),(600,865),(715,825), width=7), chair_part((585,968),(600,880), width=6),
    chair_part((650,695),(585,710),(565,745),(560,785), width=5),
    chair_part((520,715),(575,740), width=5), chair_part((195,895),(240,915),(275,960),(280,1000), width=7),
    chair_part((265,730),(270,790), width=7), asset="barber_chair")
bar("barber_chair_2", "red barber chair, middle", F, ((410,394),(418,416),(478,350)),
    chair_part((625,165),(645,143),(668,160),(668,215),(645,225),(628,210)),
    chair_part((662,185),(685,210),(690,245),(672,262),(668,240),(675,222)),
    chair_part((622,262),(645,240),(665,245),(672,280),(655,535),(625,540),(600,500),(605,380)),
    chair_part((275,512),(298,488),(530,478),(550,495),(545,528),(300,545),(278,538)),
    chair_part((297,432),(320,417),(520,412),(540,430),(535,462),(320,470),(299,458)),
    chair_part((318,558),(380,545),(525,532),(610,535),(622,585),(640,600),(640,655),(600,682),
               (540,678),(400,655),(318,615)),
    chair_part((420,710),(470,690),(520,700),(545,775),(405,778)),
    chair_part((470,660),(470,720), width=12), chair_part((520,545),(640,515), width=6),
    chair_part((545,560),(560,600), width=7), chair_part((318,545),(345,610), width=7),
    asset="barber_chair")
bar("barber_chair_3", "red barber chair, back", F, ((430,344),(472,325),(470,300)),
    chair_part((596,92),(612,80),(626,95),(626,135),(611,142),(597,130)),
    chair_part((623,110),(640,135),(648,160),(636,165),(628,140)),
    chair_part((588,175),(608,155),(626,160),(628,200),(615,372),(585,378),(575,350),(578,260)),
    chair_part((328,345),(355,327),(515,322),(532,340),(525,362),(355,372),(332,367)),
    chair_part((340,305),(365,288),(510,286),(528,300),(522,320),(365,326),(342,322)),
    chair_part((355,390),(385,378),(540,380),(590,390),(605,420),(598,455),(530,470),(520,415),(360,415)),
    chair_part((520,330),(580,318), width=5), chair_part((345,372),(372,405), width=7),
    asset="barber_chair")
bar("armchair_waiting", "peach waiting armchair with wooden arms", F, ((385,375),(400,345)),
    poly((371,336),(385,329),(403,322),(414,324),(420,330),(433,335),(442,340),(442,349),(420,352),
         (412,380),(408,396),(372,397)))
bar("sofa", "peach leather sofa", F, ((520,310),(455,300)),
    poly((381,292),(386,287),(470,288),(550,286),(553,290),(553,308),(559,309),(561,320),(560,355),
         (512,357),(470,358),(420,345),(381,335)))

# Left side: things on the counter, the counter, mirrors and cabinets.
bar("bowls", "stacked striped bowls", P, ((85,455),),
    poly((62,454),(70,444),(90,439),(115,438),(125,442),(126,452),(128,456),(125,468),(118,473),
         (102,472),(88,465),(66,460)))
bar("hand_mirror", "wooden hand mirror", P, ((150,461),),
    poly((126,461),(135,452),(152,447),(178,446),(192,447),(205,441),(222,435),(227,437),(225,441),
         (210,446),(192,455),(188,462),(175,470),(155,475),(135,475),(125,471)))
bar("tins_counter", "tins and small boxes on the counter", P, ((150,432),(140,442)),
    poly((124,436),(125,429),(141,425),(142,421),(158,420),(162,424),(162,440),(161,447),(127,453),
         (128,441)))
bar("soaps_counter", "soap boxes on the counter", P, ((170,420),),
    poly((150,417),(183,412),(189,415),(182,419),(180,427),(162,429),(160,421),(150,420)))
bar("leaflets", "papers on the counter", P, ((240,397),),
    poly((192,405),(211,394),(268,388),(278,391),(263,401),(198,407)))
bar("shaving_dish", "tray with shaving things", P, ((255,372),),
    poly((226,369),(238,365),(270,361),(277,364),(275,385),(262,386),(245,374),(228,372)))
bar("tin_green", "green-lidded tin", P, ((190,392),), poly((178,387),(186,381),(198,381),(205,388),(204,400),(179,402)))
bar("soaps_far", "soaps at the far end of the counter", P, ((303,325),),
    poly((293,320),(303,319),(322,320),(322,325),(311,326),(309,331),(294,331)))
bar("plates_stack", "stack of small dishes", P, ((341,315),), poly((331,309),(352,308),(353,320),(348,324),(334,324)))
bar("jar_large", "tall glass jar of dark liquid", P, ((321,305),),
    poly((314,287),(318,283),(325,283),(329,287),(329,322),(314,324)))
bar("bottles_shelf_far", "bottles and glassware on the far shelf", P, ((265,325),(294,305)),
    poly((232,322),(235,312),(244,313),(250,287),(256,285),(260,294),(262,283),(269,284),(272,307),
         (280,303),(285,296),(290,284),(296,283),(300,300),(312,305),(313,313),(304,316),(278,327),
         (270,335),(245,338),(232,336)))
bar("bottles_shelf_near", "bottles and tins on the near shelf", P, ((110,398),(100,370)),
    poly((83,372),(91,360),(99,353),(114,353),(121,343),(137,342),(145,355),(156,341),(161,343),
         (165,351),(184,351),(186,390),(150,402),(116,414),(88,422),(83,420)))
bar("bottle_shelf_mid", "brown bottle on the shelf", P, ((218,350),),
    poly((215,332),(218,327),(221,332),(223,338),(223,362),(214,365),(214,340)))
bar("bottles_cabinet_1", "bottles in the near wall cabinet", P, ((140,230),),
    poly((122,226),(124,220),(132,218),(134,209),(141,200),(141,187),(148,187),(149,202),(155,210),
         (157,243),(123,243)))
bar("bowls_cabinet", "bowls in the near wall cabinet", P, ((143,305),), poly((125,283),(161,282),(161,320),(150,325),(128,322)))
bar("jars_cabinet", "white jars in a wall cabinet", P, ((274,226),),
    poly((269,212),(277,212),(277,219),(280,220),(280,236),(269,236)))
bar("boxes_cabinet", "boxes on the open cabinet shelves", P, ((92,247),(95,324)),
    poly((76,240),(77,237),(99,238),(100,245),(110,247),(110,250),(76,250)),
    poly((80,317),(89,317),(89,320),(119,320),(119,329),(80,329)))
bar("globe", "small globe on top of the cabinets", P, ((209,158),), ellipse(208,158,16,16))
bar("mirror_left_near", "mirror under the near cabinets", F, ((105,335),),
    poly((82,322),(136,316),(136,385),(83,405)))
bar("mirror_left_far", "mirror under the far cabinets", F, ((240,300),),
    poly((232,292),(312,286),(312,318),(232,358)))
bar("cabinet_left_1", "near wooden wall cabinet with drawers", F, ((25,300),(175,250)),
    poly((0,150),(108,150),(170,158),(182,163),(182,395),(83,428),(55,447),(0,455)))
bar("cabinet_left_2", "second wooden wall cabinet", F, ((195,260),),
    poly((182,175),(208,176),(232,186),(233,325),(214,345),(182,365)), asset="wall_cabinet")
bar("cabinet_left_3", "third wooden wall cabinet", F, ((248,250),),
    poly((233,189),(288,188),(290,290),(233,292)), asset="wall_cabinet")
bar("cabinet_left_4", "far wooden wall cabinet", F, ((300,250),),
    poly((288,197),(313,200),(314,290),(288,293)), asset="wall_cabinet")
bar("cabinet_crown", "shaped wooden crest over the wall cabinets", F, ((60,135),(250,170)),
    poly((0,111),(100,126),(150,148),(178,161),(188,146),(204,147),(250,153),(276,171),(289,183),
         (289,200),(233,192),(182,178),(108,152),(0,152)))
bar("barber_counter", "long marble-topped barber counter with drawers", F, ((100,515),(280,370)),
    poly((0,450),(55,437),(312,310),(355,320),(368,326),(368,392),(356,420),(342,435),(336,470),
         (320,520),(312,536),(0,536)))

# Floor pieces, door and the room itself.
bar("doormat", "dark ribbed floor mat", T, ((345,520),), poly((335,498),(372,490),(372,536),(318,536)))
bar("floor_inlay_near", "patterned tile panel under the front chair", T, ((515,505),),
    poly((350,474),(529,457),(553,522),(340,536)), asset="floor_inlay")
bar("floor_inlay_far", "patterned tile panel under the back chairs", T, ((378,423),),
    poly((372,414),(505,409),(524,447),(357,462)), asset="floor_inlay")
bar("door", "panelled front door", A, ((580,320),(620,220)),
    poly((565,191),(635,190),(635,344),(565,345)))
bar("pillar_left", "green and tiled pillar", A, ((353,200),),
    poly((344,118),(362,118),(369,135),(369,320),(346,322)))
bar("ceiling_pipe", "white pipe along the top of the right wall", A, ((800,106),),
    poly((636,157),(700,135),(800,98),(962,35),(1000,22),(1003,37),(962,55),(800,115),(700,150),(640,168)))
bar("ceiling", "beamed ceiling and cornice", A, ((200,20),(600,40),(850,45)),
    poly((108,0),(1075,0),(962,42),(640,163),(545,158),(372,152),(362,118),(345,108),(270,109)))
bar("wall_tiled_left", "white tiled wall with blue band", A, ((60,60),(335,300)),
    poly((0,0),(108,0),(270,109),(345,108),(346,322),(0,460)))
bar("wall_back", "back wall with green panelling", A, ((390,165),(555,300)),
    poly((362,150),(372,152),(545,158),(640,163),(640,344),(362,345)))
bar("wall_right", "green panelled right wall", A, ((790,130),(900,350),(1000,400)),
    poly((636,163),(962,42),(1075,0),(1280,0),(1280,536),(960,536),(730,400),(692,376),(636,344)))
bar("floor", "wooden plank floor", A, ((600,420),(650,500)),
    poly((362,343),(640,343),(692,375),(730,399),(960,536),(0,536),(0,460),(346,322)))


SCENES = {"livingroom": LIVINGROOM, "bedroom": BEDROOM, "oldtown": OLDTOWN, "classroom": CLASSROOM,
          "barbershop": BARBERSHOP}

# Small props and thin metalwork benefit from using more of the encoder's
# resolution. Each prompt is run once, on either the photo or one of these crops.
CROPS = {
    "barbershop": [
        ((640,200,800,330), "statue"),
        ((440,290,570,400), "side_table"),
    ],
    "classroom": [
        ((90,0,450,240), "lamp_front_left lamp_back_left"),
        ((640,0,880,210), "lamp_front_right lamp_back_right"),
        ((420,270,560,450), "coat_bag coat"),
    ],
    "livingroom": [
        ((509,184,729,463), "stereo stand_left print outlet_left"),
        ((502,350,884,592), "books_low_right books_right tube pen"),
        ((675,245,989,500), "photo_2 flowers bottle receiver speaker_l speaker_r speaker_c player box_red subwoofer"),
        ((0,360,192,618), "chair_white"),
        ((783,242,990,418), "cord_tv cord_power"),
    ],
    "bedroom": [
        ((770,329,1280,698), "chair jug_mat runner glass_dish"),
        ((605,402,875,603), "bedside_lamp doily"),
    ],
    "oldtown": [
        ((556,560,1083,850), "chairs_near chairs_mid chairs_far"),
        ((53,374,390,692), "lamp_left sign_gilt sign_crown road_sign arch_people cars cafe_far sign_gate pedestrian_shop "
                           "pedestrians_left pedestrian_far pedestrians_right"),
        ((324,348,672,702), "lamps_far sign_yellow bicycle"),
        ((721,182,956,426), "lamp_main"),
        ((251,272,487,665), "flowers_high flowers_row flowers_mid flowers_low lamp_gate"),
        ((874,225,1280,537), "awning_near lamp_near"),
        ((410,385,758,609), "awning_mid"),
        ((45,226,299,633), "gate_tower"),
    ],
}


def segment(scene, photo, model, processor):
    full = (0, 0, *photo.size)
    crops = {key: rect for rect, keys in CROPS[scene] for key in keys.split()}
    batches = {}
    shapes = {"classroom": SHAPES, "barbershop": BAR_SHAPES}.get(scene, {})
    for p in SCENES[scene]:
        if p.id in shapes:
            continue
        rect = crops.get(p.id, full)
        x, y = rect[:2]
        box = tuple(v - offset for v, offset in zip(p.box, (x, y, x, y)))
        points = tuple(((abs(u) - x) * (1 if u >= 0 else -1), v - y) for u, v in p.points)
        batches.setdefault(rect, []).append(replace(p, box=box, points=points))

    raw = {}
    for rect, batch in batches.items():
        x, y, right, bottom = rect
        for p, scores in predict(model, processor, photo.crop(rect), batch):
            field = np.full(photo.size[::-1], -100, dtype=np.float32)
            field[y:bottom, x:right] = scores
            raw[p.id] = field
    for p in SCENES[scene]:
        if p.id in shapes:
            raw[p.id] = np.where(draw_shapes(photo.size, shapes[p.id]), 1.0, -100.0)
    return raw


def remove_islands(mask, minimum):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def expand(mask, radius):
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def refine(scene, rgb, raw):
    """Resolve occlusion in depth order and clean up the reviewed problem edges."""
    height, width = rgb.shape[:2]
    y, x = np.ogrid[:height, :width]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    m = {}
    for p in SCENES[scene]:
        x0, y0, x1, y1 = p.box
        # Discard distant islands that sometimes appear on repeated patterns.
        mask = raw[p.id] > 0
        mask[:max(0, y0-4)] = mask[y1+4:] = False
        mask[:, :max(0, x0-4)] = mask[:, x1+4:] = False
        m[p.id] = mask

    if scene == "livingroom":
        # Keep the thin fan grille and stem, excluding parallel legs of the rack.
        m["fan"] |= (raw["fan"] > -2) & (y < 298) & (gray < 152)
        m["fan"] &= (y < 298) | ((x >= 600) & (x <= 615)) | ((y >= 425) & (x >= 582))
        m["coffee_table"] &= (x >= 610) & (x <= 808)
        m["coffee_table"] |= (raw["coffee_table"] > -1.8) & (x >= 618) & (x < 793)
        # The books interrupt the lower shelf. Close the narrow slit in its
        # silhouette before subtracting their foreground pixels.
        shelf = m["coffee_table"] | m["books_low_left"] | m["books_low_right"]
        closed = cv2.morphologyEx(shelf.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9,17), np.uint8))
        m["coffee_table"] |= (closed > 0) & (x > 667) & (x < 717) & (y > 483) & (y < 508)
        m["coffee_table"] &= (y >= 420) | (x < 688)
        m["sofa_red"] |= (raw["sofa_red"] > -2) & (x > 972) & (y > 461) & (y < 504)
        m["stand_left"] &= (gray < 105) | (y < 337) | ((y > 351) & (y < 371))
        m["stand_tv"] |= (raw["stand_tv"] > -1.5) & (x > 746) & (x < 880)
        m["photo_2"] &= (x < 755) | (x > 766)
        # Walls merge in the encoder near the corner. Constrain their small
        # edge extensions by the measured corner and skirting lines.
        seam = 616 + .014*y
        base = np.where(x < 622, 545 - .226*x, 406 + .143*(x-622))
        m["wall_left"] = expand(m["wall_left"], 24) & (x < seam) & (y <= base)
        m["wall_tv"] = expand(m["wall_tv"], 47) & (x >= seam) & (y <= base)
        m["floor"] = expand(m["floor"], 13) & (y > base)
    elif scene == "bedroom":
        # Separate the narrow opening in the chair back from the dresser.
        m["chair"] &= ~((x > 1106) & (x < 1113) & (y > 476) & (y < 541) & (gray < 37))
        m["mattress"] = expand(m["mattress"], 3) & ((x < 590) | ((x > 1115) & (y > 682)))
        # A sliver of white sheet is visible between the duvet and footboard.
        m["mattress"] |= expand(m["mattress"], 13) & (x > 1115) & (y > 690)
        m["duvet_right"] = expand(m["duvet_right"], 1)
        m["bed_frame"] = expand(m["bed_frame"], 1)
        m["wall_bed"] = expand(m["wall_bed"], 8) & (x < 852) & (y < 504)
        m["wall_window"] = expand(m["wall_window"], 6) & (x >= 852) & (y < 639)
    elif scene == "classroom":
        # The lamp rods are too thin for SAM.
        for key, cx, top, bottom in (("lamp_front_left", 169, 17, 80), ("lamp_front_right", 742, 0, 28),
                                     ("lamp_back_left", 396, 129, 170), ("lamp_back_right", 797, 100, 149)):
            m[key] |= draw_shapes((width, height), (line(4, (cx, top), (cx, bottom)), ellipse(cx, top+2, 7, 3)))
    elif scene == "oldtown":
        # The pale facade shows through the sign's black scrollwork.
        m["sign_yellow"] &= (x < 589) | (gray < 165)
        m["lamps_far"] &= (x < 417) | (gray < 115)
        m["lamp_left"] &= (y <= 468) | (gray < 110)
        m["chairs_near"] &= (gray < 132) | (y < 706)
        m["chairs_mid"] &= (gray < 132) | (y < 686)
        m["chairs_far"] &= (gray < 132) | (y < 657)
        m["house_peach"] = expand(m["house_peach"], 3) & (x >= np.maximum(665, 726-.27*y))
        # The base of the peach facade is visible between the cafe chairs.
        behind_chairs = (x > 695) & (x < 1010) & (y > 620) & (y < 491 + .226*x)
        m["house_peach"] |= expand(m["house_peach"], 29) & behind_chairs
        m["house_yellow"] = expand(m["house_yellow"], 3) & (x < np.maximum(696, 729-.28*y))
        # Keep the very light skyline out of the red roof and pale facade.
        skyline = expand(m["houses_far"], 1) | (gray < 205)
        m["houses_far"] = expand(m["houses_far"], 5) & skyline & (x < 452) & ((x > 181) | (y >= 444))
        m["houses_far"] &= (x > 185) | (y < 563)
        m["house_left"] = expand(m["house_left"], 1)
        m["sky"] = expand(m["sky"], 5) | (expand(m["sky"], 15) & (gray > 205) & (y < 449))
        # SAM leaves a halo around groups of pedestrians and under the ironwork.
        road = (y >= 612 + np.maximum(x-344, 0)*.18) | ((x > 128) & (x < 198) & (y >= 559))
        m["ground"] = expand(m["ground"], 6) | (road & expand(m["ground"], 36))

    # Only visible pixels. People take part in the subtraction so they remain
    # uncovered even in the check, never counted as buildings or pavement.
    used = np.zeros((height, width), bool)
    visible = {}
    for p in SCENES[scene]:
        mask = m[p.id]
        if p.id in {"painting", "mirror", "sofa_red", "sofa_orange", "armchair_left",
                    "armchair_right", "duvet_left", "duvet_right", "footboard", "coffee_table"}:
            mask = ~remove_islands(~mask, 150)
        minimum = 30 if p.id in {"duvet_left", "duvet_right", "pillow_right", "sofa_orange",
                                 "sofa_red", "awning_mid", "awning_near"} else 8
        mask = remove_islands(mask & ~used, minimum)
        used |= mask
        if p.kind != "person":
            visible[p.id] = mask
    return visible


# Label centres in photo coordinates. Optional second pair picks a specific
# visible part for the leader line in crowded areas.
LABELS = {
    "barbershop": {
        "cup_chest": (707,280), "frame_tiny": (765,158,769,167), "jars_cabinet": (274,223),
        "soaps_far": (302,325), "bottle_shelf_mid": (216,334,218,339), "plates_stack": (340,307,344,316),
        "spotlight": (430,146), "sign_closed": (523,249), "soaps_counter": (171,421),
        "frames_by_lamp": (704,262,708,266), "frame_note": (790,236), "tin_green": (191,391),
        "plaque_mustache": (800,210,790,204), "sign_cream": (737,183), "barber_pole_small": (407,213,409,218),
        "side_table": (513,337), "towel_rail": (669,311), "jar_large": (314,289,321,291),
        "poster_red_tall": (684,159,720,159), "broom": (787,320), "frame_small_left": (333,262),
        "portrait_small": (845,141,839,143), "frame_tall_mid": (796,283,768,252),
        "frame_small_high": (865,112,859,111), "frame_news_low": (804,301,788,262),
        "photo_low_2": (889,282,868,282), "towel_right_1": (825,355,833,355), "shaving_dish": (264,373),
        "boxes_cabinet": (82,243), "lamp_wall_mid": (702,207,746,207), "frame_building": (824,178,790,173),
        "globe": (208,158), "frame_news_top": (729,140,755,168), "towel_left": (379,364),
        "photo_low_1": (873,247,845,279), "leaflets": (257,395), "tins_counter": (159,440,149,434),
        "statue": (718,242,722,251), "lamp_hanging_back": (369,178), "frame_edge": (1242,9,1273,6),
        "certificate_left": (297,205,329,217), "photo_shop_1": (869,159,866,151),
        "frame_article": (871,322,817,264), "towel_right_2": (868,373,868,364),
        "frame_newspaper": (919,229,929,251), "portrait_mid": (894,207,818,195),
        "poster_tan": (777,117,815,131), "bottles_cabinet_1": (135,225,142,228), "mirror_left_near": (93,341),
        "mirror_left_far": (239,355,239,346), "frame_moonlight_high": (884,94,892,102),
        "bowls_cabinet": (144,300), "cart_items": (751,393), "frame_label_blue": (954,75,954,89),
        "frame_moonlight_left": (292,158,303,170), "frames_far_cluster": (645,184,677,196),
        "photo_bus": (896,300,896,260), "shelf_right": (1171,204), "shelf_books": (656,241,685,241),
        "photo_shop_2": (960,113,904,134), "bowls": (113,458,108,455), "frame_blue_1948": (1187,68),
        "frame_moonlight_low": (981,319,944,306), "doormat": (350,515), "hand_mirror": (175,461,154,461),
        "armchair_waiting": (394,338), "floor_inlay_far": (378,423), "picture_behind_pole": (959,185,931,154),
        "picture_board": (609,206,728,226), "poster_shave": (959,167,897,190),
        "frames_over_window": (489,173,432,173), "plaque_brown": (1053,83,1046,83),
        "cabinet_left_4": (291,244,302,251), "radiator": (646,292,659,297), "fan_ceiling": (393,98),
        "barber_chair_3": (467,358,419,350), "bottles_shelf_right": (1172,282),
        "bottles_shelf_far": (249,307,260,319), "barber_pole": (947,139), "frames_back_left": (387,231,384,223),
        "painting_landscape": (1193,117), "portrait_writer": (996,57,996,89),
        "portrait_large": (966,262,854,222), "bottles_cabinet_right": (1217,337,1255,337),
        "floor_inlay_near": (520,501), "sign_witloff": (1099,264,1115,274), "pillar_left": (350,136,356,150),
        "lamp_wall_right": (1088,179), "lamp_hanging_front": (290,117,301,124),
        "photo_ship": (1029,301,1040,308), "poster_teal": (1098,101,1100,97),
        "cabinet_left_3": (237,271,258,259), "barber_chair_2": (433,405,440,408),
        "bottles_shelf_near": (105,383,113,383), "cabinet_crown": (252,176,242,170),
        "ceiling_pipe": (962,39,964,44), "chest_drawers": (718,332,720,328), "sofa": (442,312),
        "cabinet_left_2": (200,253,208,261), "chair_brown": (844,433), "wall_back": (585,166,561,175),
        "door": (600,226), "newspapers": (1075,485), "window": (466,231,460,230), "caricatures": (1019,217),
        "trolley": (723,444), "barber_chair_1": (426,503,428,499), "tube_lamp": (1194,28),
        "cabinet_right": (1233,229), "display_counter": (941,496), "cash_register": (1151,392),
        "wall_tiled_left": (82,61), "floor": (604,425), "cabinet_left_1": (48,198), "barber_counter": (272,477),
        "wall_right": (1006,388), "ceiling": (579,80),
    },
    # Only crowded classroom ids; the rest are placed automatically.
    "classroom": {
        "vent_back": (322,112,362,136), "pipes_back": (295,160,333,139),
        "clock": (640,158,680,180), "number_board_1": (573,171,615,190),
        "number_board_2": (855,187,785,185), "lamp_back_right": (870,140,815,160), "desk_chair_l5": (60,398,100,441),
        "desk_chair_l4": (110,380,110,418), "desk_chair_l3": (215,398,190,430),
        "desk_chair_r4": (1055,420,985,442), "desk_chair_r5": (905,370,880,440),
        "teacher_chair": (960,390,930,405), "books_desk": (720,385,765,412),
        "boxes_desk": (835,385,822,412),
    },
    "livingroom": {
        "sofa_orange": (262,633), "sofa_red": (1082,561), "remote": (1057,459),
        "armchair_left": (263,376), "armchair_right": (464,383), "box_green": (314,457),
        "side_table": (429,495), "chair_white": (60,378), "stool": (555,515),
        "coffee_table": (520,472,623,464), "books_left": (528,442), "tube": (663,451),
        "books_right": (797,465), "pen": (708,465), "books_low_left": (626,587),
        "books_low_right": (729,613), "rug": (742,555), "mat": (843,596),
        "fan": (589,200), "stereo": (659,239), "stand_left": (521,332,583,364),
        "print": (688,280), "tv": (835,244), "flowers": (728,222), "bottle": (733,283),
        "speaker_l": (750,324), "speaker_c": (826,359), "speaker_r": (941,293),
        "player": (942,320), "receiver": (843,486), "stand_tv": (940,341,874,344),
        "subwoofer": (993,415), "box_red": (923,496), "photo_1": (680,333),
        "photo_2": (721,359,747,409), "photo_3": (1086,412), "photo_4": (1224,534),
        "wall_clock": (848,109), "bulb": (694,56), "curtain_left": (94,57),
        "curtain_center": (303,67), "curtain_right": (483,81), "window_left": (66,234),
        "window_center": (267,254,286,224), "window_right": (493,264,517,234),
        "door_frame": (1196,259), "ceiling": (597,14), "wall_left": (578,124),
        "wall_tv": (1041,161), "floor": (735,744), "outlet_left": (516,308),
        "outlet_right": (1023,339), "cord_tv": (947,245,896,299),
        "cord_power": (1031,382,933,391),
    },
    "bedroom": {
        "footboard": (1212,795), "duvet_left": (515,760), "duvet_right": (929,623),
        "pillow_lace": (388,490), "pillow_left": (207,690), "pillow_right": (564,551),
        "mattress": (123,809), "bed_frame": (203,540), "bedside_lamp": (689,392),
        "doily": (650,457), "bedside_table": (778,443,758,506), "table_left": (64,749,11,724),
        "chair": (1180,532,1100,508), "jug": (845,310), "jug_mat": (796,366,860,404),
        "glass_dish": (995,346), "runner": (1084,388,1052,426), "dresser": (927,495),
        "mirror": (1003,236), "painting": (335,277), "curtain": (1163,179),
        "window": (1236,287), "ceiling": (861,31), "wall_bed": (682,207),
        "wall_window": (953,111), "floor": (1246,562),
    },
    "oldtown": {
        "planter_1": (547,706), "planter_2": (646,732), "planter_3": (830,792),
        "planter_4": (1054,787), "planter_left": (56,694), "bicycle": (440,691),
        "chairs_far": (594,585,674,640), "chairs_mid": (701,803,724,707),
        "chairs_near": (940,837,922,750), "sunflowers": (1098,584),
        "rack_right": (848,548), "rack_center": (762,515), "rack_left": (667,522),
        "awning_near": (1091,392), "awning_mid": (545,501), "awning_far": (362,539),
        "lamp_near": (1223,468), "lamp_main": (762,216), "lamp_left": (68,402),
        "lamps_far": (377,430), "sculpture": (741,385), "sign_near": (965,340),
        "sign_red": (849,470), "sign_yellow": (550,384), "plaque": (653,395),
        "sign_gray": (453,461), "sign_black": (295,500), "sign_gilt": (330,452),
        "sign_crown": (258,415), "road_sign": (50,487), "tower_clock": (228,396),
        "gate_tower": (165,244,161,342), "house_peach": (995,98), "house_yellow": (605,262),
        "house_gray": (469,353), "house_left": (57,270), "houses_far": (388,285),
        "sky": (271,126), "ground": (355,770), "cars": (138,657,172,555),
        "flowers_high": (293,291,355,333), "flowers_row": (284,353,351,411),
        "flowers_mid": (420,390,413,452), "flowers_low": (401,645,402,572),
        "lamp_gate": (219,509), "sign_gate": (66,553), "cafe_far": (295,687),
    },
}


def overview(scene, image, masks):
    """Draw the original photo at 2x for legible ids even on small props."""
    palette = [
        "#54fff4", "#ffdf5d", "#ff82b7", "#abff66", "#98acff", "#ff994e",
        "#6adeff", "#f7aaff", "#65ffab", "#ff726c", "#fff497", "#bd96ff",
    ]
    colors = {key: palette[i % len(palette)] for i, key in enumerate(masks)}
    canvas = image.resize((2*image.width, 2*image.height), Image.Resampling.LANCZOS)
    pixels = np.array(canvas)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 19)
    ink = "#101824"
    for key in reversed(masks):
        contours, _ = cv2.findContours(masks[key].astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        # Simplify subpixel steps only in the illustration, never in a mask.
        curves = [cv2.approxPolyDP(c, .75, True)*2 for c in contours]
        for color, pen in ((ink, 4), (colors[key], 2)):
            cv2.polylines(pixels, curves, True, ImageColor.getrgb(color), pen, cv2.LINE_AA)

    canvas = Image.fromarray(pixels)
    draw = ImageDraw.Draw(canvas)
    boxes = {}
    for key, mask in masks.items():
        if key in LABELS.get(scene, {}):
            cx, cy, *anchor = LABELS[scene][key]
        else:  # label at the deepest point of the visible mask
            depth = cv2.distanceTransform(np.pad(mask, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            cx, cy = cv2.minMaxLoc(depth)[3]
            cx = min(max(cx, 40), image.width - 40)
            cy, anchor = min(max(cy, 9), image.height - 9), []
        half = round(draw.textlength(key, font=font)/2) + 10
        box = (cx*2-half, cy*2-16, cx*2+half, cy*2+16)
        boxes[key] = box
        if mask[cy, cx] and not anchor:
            continue
        if not anchor:
            anchor = cv2.minMaxLoc(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5))[3]
        u, v = (2*t for t in anchor)
        edge = (max(box[0], min(u, box[2])), max(box[1], min(v, box[3])))
        draw.line([edge, (u,v)], fill=ink, width=5)
        draw.line([edge, (u,v)], fill=colors[key], width=3)
        draw.ellipse((u-5,v-5,u+5,v+5), fill=colors[key], outline=ink, width=2)
    for key, box in boxes.items():
        draw.rounded_rectangle(box, radius=6, fill=ink, outline=colors[key], width=2)
        draw.text(((box[0]+box[2])//2, box[1]+14), key, anchor="mm", fill="white", font=font)
    return canvas


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    return [x, y, x+w, y+h]


def generate(scene, model, processor):
    path = INPUT / f"{scene}.jpg"
    photo = Image.open(path).convert("RGB")
    masks = refine(scene, np.asarray(photo), segment(scene, photo, model, processor))
    directory = OUTPUT / scene
    (directory / "masks").mkdir(parents=True, exist_ok=True)
    data = {"photo": f"../../../inputs/{path.name}", "width": photo.width, "height": photo.height,
            "removed": [], "objects": []}
    if scene == "oldtown":
        data["outdoor"] = True
    for p in SCENES[scene]:
        if p.kind == "person":
            data["removed"].append({"name": p.name, "why": REASON})
            continue
        mask = masks[p.id]
        if not mask.any():
            raise ValueError(f"{scene}/{p.id} has no visible pixels")
        filename = f"masks/{p.id}.png"
        Image.fromarray(mask.astype(np.uint8)*255).save(directory / filename)
        data["objects"].append(dict(id=p.id, name=p.name, kind=p.kind, bbox=bounds(mask),
                                    mask=filename, area=float(mask.mean()), asset=p.asset or p.id))
    overview(scene, photo, masks).save(directory / "overview.png")
    (directory / "scene.json").write_text(json.dumps(data, indent=2) + "\n")
    return directory


def check(directory):
    data = json.loads((directory / "scene.json").read_text())
    scene = directory.name
    expected = {p.id: p for p in SCENES[scene] if p.kind != "person"}
    removed = [{"name": p.name, "why": REASON} for p in SCENES[scene] if p.kind == "person"]
    if data["removed"] != removed or data.get("outdoor", False) is not (scene == "oldtown"):
        raise ValueError(f"{scene}: inconsistent removal log or outdoor flag")
    photo = (directory / data["photo"]).resolve()
    size = (data["width"], data["height"])
    with Image.open(photo) as im:
        if photo != INPUT / f"{scene}.jpg" or im.size != size:
            raise ValueError(f"{scene}: photo metadata mismatch")
    with Image.open(directory / "overview.png") as im:
        if im.format != "PNG" or im.size != (2*size[0], 2*size[1]):
            raise ValueError(f"{scene}: unexpected overview format or dimensions")
        im.verify()
    if {p.stem for p in (directory / "masks").glob("*.png")} != set(expected):
        raise ValueError(f"{scene}: missing or unlisted mask files")
    covered = np.zeros(size[::-1], bool)
    for obj in data["objects"]:
        key = obj["id"]
        p = expected.pop(key, None)
        if p is None or obj["name"] != p.name or obj["kind"] != p.kind or obj["asset"] != (p.asset or key):
            raise ValueError(f"{scene}/{key}: duplicate or unexpected object metadata")
        if obj["mask"] != f"masks/{key}.png":
            raise ValueError(f"{scene}/{key}: mask path mismatch")
        with Image.open(directory / obj["mask"]) as im:
            if im.format != "PNG" or im.size != size or im.mode != "L":
                raise ValueError(f"{scene}/{key}: expected full-size 8-bit grayscale PNG")
            a = np.asarray(im)
        mask = a == 255
        if not mask.any() or np.any((a != 0) & ~mask):
            raise ValueError(f"{scene}/{key}: empty or nonbinary mask")
        for x, y in p.points:
            if mask[y, abs(x)] != (x >= 0):
                raise ValueError(f"{scene}/{key}: mask disagrees with click at {(abs(x), y)}")
        if bounds(mask) != obj["bbox"] or not np.isclose(mask.mean(), obj["area"], rtol=0, atol=1e-9):
            raise ValueError(f"{scene}/{key}: incorrect bounds or area")
        if np.any(covered & mask):
            raise ValueError(f"{scene}/{key}: pixels also assigned to another object")
        covered |= mask
    if expected:
        raise ValueError(f"{scene}: missing objects {list(expected)}")
    for p in SCENES[scene]:
        if p.kind == "person" and any(covered[y, x] for x, y in p.points if x >= 0):
            raise ValueError(f"{scene}: retained pixels at a removal click for {p.name}")
    # Eight neighbours, including diagonal contacts. Do not exempt removed people.
    _, _, stats, _ = cv2.connectedComponentsWithStats((~covered).astype(np.uint8), connectivity=8)
    largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    print(f"{scene}: {len(data['objects'])} objects, uncovered {(~covered).mean():.4%}, "
          f"largest uncovered blob {largest} px ({largest/covered.size:.4%})")
    if largest * 100 >= covered.size:
        raise ValueError(f"{scene}: uncovered component reaches 1%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify existing scene directories")
    parser.add_argument("scenes", nargs="*", help="scene names, or directories with --check")
    args = parser.parse_args()
    if args.check:
        for directory in map(Path, args.scenes or [OUTPUT / s for s in SCENES]):
            check(directory)
    else:
        names = args.scenes or list(SCENES)
        if set(names) - SCENES.keys():
            parser.error("expected scene names from " + ", ".join(SCENES))
        model, processor = load_sam()
        for scene in names:
            check(generate(scene, model, processor))


if __name__ == "__main__":
    main()
