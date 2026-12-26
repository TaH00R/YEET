import numpy as np
import pytest

from yeet.vision.shift_consensus import merge_views, predict_consensus, shift_up


def entity(kind, score, bbox=(460, 651, 30, 30)):
    return {"kind": kind, "score": score, "bbox": list(bbox)}


def kinds(entities):
    return [item["kind"] for item in entities]


def test_competing_species_resolved_by_votes():
    views = [
        [entity("white", 0.40), entity("yellow", 0.33), entity("pink", 0.32)],
        [entity("white", 0.40)],
        [entity("white", 0.33), entity("pink", 0.31)],
    ]

    assert kinds(merge_views(views)) == ["white"]


def test_close_species_vote_stays_ambiguous():
    views = [[entity("white", 0.40), entity("pink", 0.38)]] * 3

    assert sorted(kinds(merge_views(views))) == ["pink", "white"]


def test_pig_seen_in_one_view_is_proposed():
    assert kinds(merge_views([[], [entity("pig", 0.54)], []])) == ["pig"]


def test_bird_seen_in_one_view_is_ignored():
    assert merge_views([[], [entity("blue", 0.54)], []]) == []


def test_neighbouring_birds_are_preserved():
    birds = [
        entity("red", 0.7, (428, 732, 20, 20)),
        entity("white", 0.7, (389, 710, 38, 43)),
    ]

    assert len(merge_views([birds] * 3)) == 2


def test_boxes_are_mapped_back_to_the_original_frame():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[40:60, 30:50] = 255

    def predict(view):
        rows, columns = np.nonzero(view[:, :, 0])

        return {
            "entities": [
                entity("red", 0.8, (columns.min(), rows.min(), 20, 20)),
            ]
        }

    result = predict_consensus(predict, image)

    assert [item["bbox"] for item in result["entities"]] == [[30, 40, 20, 20]]


def test_shift_preserves_shape():
    image = np.arange(24, dtype=np.uint8).reshape(4, 2, 3)

    assert shift_up(image, 2).shape == image.shape
    assert np.array_equal(shift_up(image, 2)[0], image[2])


@pytest.mark.parametrize("support", [0, 4])
def test_invalid_support(support):
    with pytest.raises(ValueError):
        merge_views([[], [], []], support)


def test_fragment_on_a_stronger_bird_is_removed():
    red = entity("red", 0.8, (370, 841, 24, 21))
    fragment = entity("blue", 0.36, (381, 847, 15, 15))

    assert kinds(merge_views([[red, fragment]] * 3)) == ["red"]


def test_merged_box_uses_median_edges():
    views = [
        [entity("white", 0.6, (391, 705, 38, 45))],
        [entity("white", 0.7, (390, 710, 37, 43))],
        [entity("white", 0.7, (390, 711, 36, 42))],
    ]

    assert merge_views(views)[0]["bbox"] == [390, 710, 37, 43]
