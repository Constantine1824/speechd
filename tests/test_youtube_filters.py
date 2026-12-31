from data.ingest_youtube import (
    FilterDefaults,
    SourceEntry,
    _is_bot_challenge,
    _is_rate_limit_error,
    build_search_target,
    dedup_video_ids,
    filter_metadata,
    hint_speaker_count,
    is_creative_commons,
    load_sources_yaml,
)


def _valid_meta(**overrides):
    meta = {
        "id": "abc123",
        "title": "Deep Dive Podcast Episode 12",
        "description": "A thoughtful conversation on audio engineering.",
        "duration": 45 * 60,  # 45 minutes
        "license": "Creative Commons Attribution license (reuse allowed)",
        "language": "en",
        "is_live": False,
    }
    meta.update(overrides)
    return meta


def test_load_starter_youtube_yaml():
    defaults, sources = load_sources_yaml("data/configs/youtube_sources.yaml")
    assert defaults.min_duration_min == 10.0
    assert defaults.max_duration_min == 90.0
    assert defaults.creative_commons_only is True
    assert sources == []


def test_filter_accepts_valid_cc_podcast():
    ok, reason = filter_metadata(_valid_meta(), FilterDefaults())
    assert ok is True
    assert reason is None


def test_filter_enforces_10_to_90_minute_bounds():
    defaults = FilterDefaults()
    ok_short, r_short = filter_metadata(_valid_meta(duration=9 * 60 + 59), defaults)
    assert not ok_short and "too short" in r_short

    ok_edge_max, _ = filter_metadata(_valid_meta(duration=90 * 60), defaults)
    assert ok_edge_max is True

    ok_long, r_long = filter_metadata(_valid_meta(duration=90 * 60 + 1), defaults)
    assert not ok_long and "too long" in r_long


def test_filter_defaults_to_creative_commons_only():
    defaults = FilterDefaults()
    assert is_creative_commons("Creative Commons Attribution license (reuse allowed)")
    assert is_creative_commons("CC BY 4.0")
    assert not is_creative_commons("Standard YouTube License")
    assert not is_creative_commons(None)

    ok_std, r_std = filter_metadata(_valid_meta(license="Standard YouTube License"), defaults)
    assert not ok_std and "license" in r_std

    ok_missing, r_missing = filter_metadata(_valid_meta(license=None), defaults)
    assert not ok_missing and "license" in r_missing

    ok_override, _ = filter_metadata(
        _valid_meta(license="Standard YouTube License"), defaults, allow_non_cc=True
    )
    assert ok_override is True


def test_filter_blocks_keywords_live_and_duplicates():
    defaults = FilterDefaults()
    ok_kw, r_kw = filter_metadata(_valid_meta(title="Relaxing LoFi Study Beats"), defaults)
    assert not ok_kw and "blocked keyword" in r_kw

    ok_live, r_live = filter_metadata(_valid_meta(is_live=True), defaults)
    assert not ok_live and "livestream" in r_live

    ok_dup, r_dup = filter_metadata(_valid_meta(id="dup1"), defaults, seen_ids={"dup1"})
    assert not ok_dup and "duplicate" in r_dup


def test_dedup_video_ids():
    entries = [
        SourceEntry(url="https://youtu.be/1", video_id="1"),
        SourceEntry(url="https://youtu.be/2", video_id="2"),
        SourceEntry(url="https://youtu.be/2", video_id="2"),
    ]
    out = dedup_video_ids(entries, seen_ids={"1"})
    assert [e.video_id for e in out] == ["2"]


def test_hint_speaker_count():
    assert hint_speaker_count("Solo Podcast Episode 5") == 1
    assert hint_speaker_count("Tech Talk w/ Jane Doe") == 2
    assert hint_speaker_count("3-Person Roundtable on AI") == 3
    assert hint_speaker_count("Random Episode Title") is None


def test_rate_limit_and_bot_challenge_detection():
    assert _is_rate_limit_error("ERROR: HTTP Error 429: Too Many Requests")
    assert _is_rate_limit_error("Rate limit exceeded")
    assert not _is_rate_limit_error("Video unavailable")

    assert _is_bot_challenge("Sign in to confirm you're not a bot")
    assert _is_bot_challenge("CAPTCHA required")
    assert not _is_bot_challenge("HTTP Error 429: Too Many Requests")


def test_build_search_target_uses_native_cc_filter():
    cc_url = build_search_target("solo podcast", max_results=25, cc_only=True)
    assert "youtube.com/results?" in cc_url
    assert "search_query=solo+podcast" in cc_url
    assert "sp=EgIwAQ%3D%3D" in cc_url

    plain_target = build_search_target("solo podcast", max_results=25, cc_only=False)
    assert plain_target == "ytsearch25:solo podcast"
