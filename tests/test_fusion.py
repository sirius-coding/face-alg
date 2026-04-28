from face_alg.fusion import TemporalFusion


def test_temporal_fusion_risk_level_progresses():
    fusion = TemporalFusion()
    track_id = "trk-01"
    out = None
    for _ in range(20):
        out = fusion.fuse(
            track_id,
            {
                "emotion": {"label": "fear", "confidence": 0.9},
                "head_eye_actions": {"eyes_closed": True, "gaze_off": True},
                "body_actions": {"large_motion": True},
            },
        )

    assert out is not None
    assert out["risk_level"]["level"] == "high"
    assert "factors" in out["risk_level"]
