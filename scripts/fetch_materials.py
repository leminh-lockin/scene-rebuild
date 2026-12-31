"""Download CC0 material sets (Poly Haven, 2k JPG) into models/materials/<id>/{base,rough,normal,height,ao}.jpg and one HDRI set."""
import concurrent.futures as cf, json, sys, urllib.request
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "models/materials"
IDS = """brown_leather fabric_leather_01 fabric_leather_02 leather_red_02 leather_red_03 leather_white rough_linen terry_cloth
quatrefoil_jacquard_fabric fabric_pattern_05 fabric_pattern_07 painted_plaster_wall plastered_wall plastered_wall_02 plastered_wall_04 beige_wall_001 white_plaster_02
large_floor_tiles_02 floor_tiles_02 floor_tiles_06 floor_tiles_09 granite_tile granite_tile_03 concrete_tiles_02 interior_tiles marble_01 slate_floor_02
rosewood_veneer1 sapele_veneer black_walnut_veneer_01 oak_veneer_01 oak_veneer_03 wood_table_001 dark_wood old_wood_floor wood_floor_deck wood_planks_grey
dirty_carpet cobblestone_floor_04 cobblestone_floor_08 cobblestone_square cobblestone_pavement clay_roof_tiles clay_roof_tiles_02 roof_tiles_14
yellow_plaster rough_plaster_03 plaster_grey_04 painted_concrete metal_plate_02 brushed_concrete green_metal_rust sandstone_blocks_05""".split()
HDRI = "overcast_soil_puresky kloofendal_48d_partly_cloudy_puresky kloofendal_overcast_puresky photo_studio_loft_hall small_empty_room_1".split()
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "scene-rebuild/0.1"}), timeout=90).read()
def mat(i):
    try: d = json.loads(get(f"https://api.polyhaven.com/files/{i}"))
    except Exception as e: return f"skip {i} {e}"
    o = OUT / i; o.mkdir(parents=True, exist_ok=True); n = []
    for key, name in (("Diffuse", "base"), ("Rough", "rough"), ("nor_gl", "normal"), ("Displacement", "height"), ("AO", "ao")):
        f = o / f"{name}.jpg"
        if key in d and not f.exists(): f.write_bytes(get(d[key]["2k"]["jpg"]["url"]))
        if f.exists(): n.append(name)
    return f"{i} {n}"
def hdr(i):
    f = OUT / "hdri" / f"{i}.hdr"; f.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not f.exists(): f.write_bytes(get(json.loads(get(f"https://api.polyhaven.com/files/{i}"))["hdri"]["2k"]["hdr"]["url"]))
        return f"hdri {i}"
    except Exception as e: return f"skip hdri {i} {e}"
if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as ex:
        r = list(ex.map(mat, sys.argv[1:] or IDS)) + ([] if sys.argv[1:] else list(ex.map(hdr, HDRI)))
    print("\n".join(x for x in r if x.startswith("skip"))); print(len([x for x in r if not x.startswith("skip")]), "sets ready")
