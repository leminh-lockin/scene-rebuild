import json
import re

from PIL import Image
import pytest

from city import show


@pytest.fixture
def views(tmp_path):
    rows = {}
    for picture in ("06", "07", "08", "09"):
        reference = tmp_path / f"secret-{picture}.jpg"
        Image.new("RGB", (24, 12), "#674340").save(reference)
        row = {"picture": reference.name}
        for method, color in (("frontier", "red"), ("local", "green"), ("plain", "blue")):
            directory = tmp_path / f"{picture}-{method}"
            directory.mkdir()
            row[method] = directory.name
            for view in show.VIEWS:
                Image.new("RGB", (25, 13), color).save(directory / f"{view}.png")
        rows[picture] = row
    manifest = tmp_path / "VIEWS.json"
    manifest.write_text(json.dumps(rows))
    return manifest


def test_flight_eases_and_avoids_a_near_building():
    assert show.flight_pose(0) == (0, 0, 0, 0)
    assert show.flight_pose(.5) == (0, 30, 0, 15)
    assert show.flight_pose(1) == (0, 60, 0, 30)
    assert show.ease(.01) < .001
    assert 1 - show.ease(.99) < .001

    def clear(offset, clearance):
        side, forward, rise = offset
        return ((side - 1)**2 + (forward - 35)**2 + rise**2)**.5 > clearance

    assert show.safe_flight(lambda *_: True) == (0, 0)
    side, rise = show.safe_flight(clear)
    assert (side, rise) != (0, 0)
    assert all(clear(show.flight_pose(i / 480, side, rise)[:3], 6) for i in range(481))
    assert len(show.depth_frames(480)) == 10
    assert show.depth_frames(480)[479] == "09.npz"
    with pytest.raises(ValueError, match="No clear flight"):
        show.safe_flight(lambda *_: False)


def test_vote_shuffles_all_pairs_and_keeps_key_separate(views, tmp_path):
    order, pairs = show.ballot_pairs(views)
    assert (order, pairs) == show.ballot_pairs(views)
    assert len({(p["picture"], p["view"], p["method"]) for p in pairs}) == 24
    assert [p["picture"] for p in pairs] != sorted(p["picture"] for p in pairs)
    assert sum(p["left"] == "plain" for p in pairs) == 12
    for (_, left, right), pair in zip(order, pairs):
        assert left.parent.name == f'{pair["picture"]}-{pair["left"]}'
        assert right.parent.name == f'{pair["picture"]}-{pair["right"]}'
    out = tmp_path / "vote.html"
    show.vote(views, out)
    page = out.read_text()
    encoded = json.loads(re.search(r"const data = (.*);", page)[1])
    key = json.loads((tmp_path / "vote_key.json").read_text())
    assert key["id"] == encoded["id"]
    assert key["pairs"] == pairs
    assert len(encoded["pairs"]) == 24
    assert len(encoded["images"]) == 40
    assert "image/jpeg;base64," in page
    assert "localStorage.setItem" in page
    assert 'link.download = "votes.json"' in page
    for marker in ("secret-", "frontier", "plain", "local form", "vote_key"):
        assert marker not in page
    assert out.stat().st_size < 25_000_000


def test_count_uses_frontier_preference_and_requires_three_losses(views, capsys):
    _, pairs = show.ballot_pairs(views)
    key = {"id": "one", "pairs": pairs}
    answers = []
    for pair in pairs:
        plain = next(side for side in show.SIDES[:2] if pair[side] == "plain")
        prefer = plain if pair["method"] == "local" or (
            pair["picture"] != "09" and pair["view"] != "picture"
        ) else "equal"
        answers.append({"prefer": prefer, "likeness": "equal"})
    votes = {"id": "one", "answers": answers}
    pictures, by_view, losses = show.count(votes, key)
    assert losses == 3
    assert by_view["picture"]["frontier"]["prefer"]["equal"] == 4
    assert pictures["06"]["frontier"]["prefer"]["plain"] == 2
    assert pictures["09"]["local"]["prefer"]["plain"] == 3
    key_path, votes_path = views.parent / "key.json", views.parent / "votes.json"
    key_path.write_text(json.dumps(key))
    votes_path.write_text(json.dumps(votes))
    show.main(["count", str(votes_path), str(key_path)])
    assert capsys.readouterr().out.splitlines()[-1] == "KIT TOO WEAK"
    answers[next(i for i, p in enumerate(pairs) if (p["picture"], p["method"], p["view"])
                 == ("06", "frontier", "right"))] = {}
    pictures, _, losses = show.count(votes, key)
    assert pictures["06"]["frontier"]["prefer"]["missing"] == 1
    assert losses == 2
    with pytest.raises(ValueError, match="different ballots"):
        show.count(votes, {**key, "id": "other"})


def test_sheet_contains_the_four_images(views, tmp_path):
    row = json.loads(views.read_text())["09"]
    out = tmp_path / "sheet.jpg"
    images = [tmp_path / row[method] / "picture.png" for method in (*show.METHODS, "plain")]
    show.main(["sheet", str(tmp_path / row["picture"]), *map(str, images), str(out)])
    with Image.open(out) as result:
        assert result.format == "JPEG"
        assert result.size == (1648, 1048)
        assert result.getpixel((416, 286))[0] > 70
        assert result.getpixel((1232, 286))[0] > 200
        assert result.getpixel((416, 802))[1] > 100
        assert result.getpixel((1232, 802))[2] > 200
