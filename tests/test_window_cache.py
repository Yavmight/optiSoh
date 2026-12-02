"""Tests for 10 mV quantized window cache with disk persistence."""

import numpy as np
from optiSoh.contracts.schemas import FeatureMatrixBundle
from optiSoh.features.window_cache import WindowFeatureCache, enumerate_quantized_windows


def test_cache_quantization():
    cache = WindowFeatureCache(cache_dir=None, enable_disk=False)
    s, e = cache.quantize(3.604, 4.098)
    assert s == 3600
    assert e == 4100


def test_cache_in_memory_and_disk_persistence(tmp_path):
    cache = WindowFeatureCache(cache_dir=tmp_path / "feat_cache", enable_disk=True)

    dummy_matrix = np.ones((5, 12))
    key = cache.put(3.60, 4.10, dummy_matrix)
    assert key == (3600, 4100)
    assert cache.contains(3.60, 4.10)
    assert len(cache) == 1

    # Verify retrieval from memory
    retrieved = cache.get(3.60, 4.10)
    assert retrieved is not None
    np.testing.assert_array_equal(retrieved, dummy_matrix)

    # Clear memory cache and verify retrieval from disk
    cache.memory_cache.clear()
    assert len(cache.memory_cache) == 0
    retrieved_from_disk = cache.get(3.60, 4.10)
    assert retrieved_from_disk is not None
    np.testing.assert_array_equal(retrieved_from_disk, dummy_matrix)


def test_cache_get_or_compute():
    cache = WindowFeatureCache(cache_dir=None, enable_disk=False)
    computed_counter = [0]

    def compute_fn(v_start: float, v_end: float) -> np.ndarray:
        computed_counter[0] += 1
        return np.full((3, 4), v_end - v_start)

    # First call: computes and stores
    mat1 = cache.get_or_compute(3.65, 4.05, compute_fn)
    assert computed_counter[0] == 1

    # Second call with same quantized window: returns cached without recomputation
    mat2 = cache.get_or_compute(3.652, 4.048, compute_fn)
    assert computed_counter[0] == 1
    np.testing.assert_array_equal(mat1, mat2)


def test_p2_4_feature_matrix_bundle_cache_disk_roundtrip(synthetic_bundle, tmp_path):
    """Verify full FeatureMatrixBundle (X, y_soh, cell_indices, cycle_indices) round-trips via .npz."""
    cache = WindowFeatureCache(cache_dir=tmp_path / "bundle_cache", enable_disk=True)

    # Mark 3 cycles incomplete below 3.80 V to verify aligned metadata filtering
    for c in synthetic_bundle.cycles[:3]:
        low_mask = c.v_grid < 3.80 - 1e-6
        c.q_norm[low_mask] = np.nan
        c.dq_dv[low_mask] = np.nan

    fmb_mem = cache.get_or_compute_bundle(3.604, 4.098, synthetic_bundle.cycles)
    assert isinstance(fmb_mem, FeatureMatrixBundle)
    assert (fmb_mem.window.v_start, fmb_mem.window.v_end) == (3.60, 4.10)
    expected_n = len(synthetic_bundle.cycles) - 3
    assert fmb_mem.X.shape == (expected_n, 42)
    assert fmb_mem.y_soh.shape == (expected_n,)
    assert fmb_mem.cell_indices.shape == (expected_n,)
    assert fmb_mem.cycle_indices.shape == (expected_n,)
    assert np.all(np.isfinite(fmb_mem.X))

    # Reload strictly from disk (.npz) after clearing RAM cache
    cache.clear(clear_disk=False)
    assert len(cache) == 0
    assert cache.contains(3.60, 4.10)

    fmb_disk = cache.get(3.60, 4.10)
    assert isinstance(fmb_disk, FeatureMatrixBundle)
    assert fmb_disk.feature_names == fmb_mem.feature_names
    np.testing.assert_allclose(fmb_disk.X, fmb_mem.X)
    np.testing.assert_allclose(fmb_disk.y_soh, fmb_mem.y_soh)
    np.testing.assert_array_equal(fmb_disk.cell_indices, fmb_mem.cell_indices)
    np.testing.assert_array_equal(fmb_disk.cycle_indices, fmb_mem.cycle_indices)

    # Verify quantized window enumeration count on [3.60, 4.10] V, 150 mV min width, 10 mV step
    windows = enumerate_quantized_windows(3.60, 4.10, 0.15, 10)
    assert len(windows) == 666
    assert windows[0] == (3.60, 3.75)
    assert windows[-1] == (3.95, 4.10)


def test_concurrent_disk_cache_writes_are_atomic_and_race_safe(synthetic_bundle, tmp_path):
    """Verify concurrent misses writing the same .npz window do not corrupt files or raise PermissionError."""
    from concurrent.futures import ThreadPoolExecutor

    cache_dir = tmp_path / "race_cache"

    def worker(_idx: int) -> FeatureMatrixBundle:
        # Separate cache instance per worker (mirrors multi-worker cold disk cache misses)
        local_cache = WindowFeatureCache(cache_dir=cache_dir, enable_disk=True)
        return local_cache.get_or_compute_bundle(3.70, 4.05, synthetic_bundle.cycles)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(12)))

    for res in results:
        assert res.X.shape == (len(synthetic_bundle.cycles), 42)
        assert np.all(np.isfinite(res.X))

    # Ensure no leftover .tmp_* files remain in cache_dir
    leftovers = list(cache_dir.glob(".tmp_*"))
    assert leftovers == []


def test_lru_max_memory_entries_evicts_oldest_while_preserving_disk(tmp_path):
    """Verify bounded LRU memory_cache caps RAM continuously and reloads evicted entries from disk."""
    cache = WindowFeatureCache(cache_dir=tmp_path / "lru_cache", enable_disk=True, max_memory_entries=2)
    cache.put(3.60, 3.80, np.ones((2, 3)))
    cache.put(3.65, 3.85, np.ones((2, 3)) * 2.0)
    # Touch (3600, 3800) so (3650, 3850) becomes the least-recently-used key
    _ = cache.get(3.60, 3.80)
    cache.put(3.70, 3.90, np.ones((2, 3)) * 3.0)

    assert len(cache.memory_cache) == 2
    assert (3600, 3800) in cache.memory_cache
    assert (3700, 3900) in cache.memory_cache
    assert (3650, 3850) not in cache.memory_cache

    # Evicted key remains on disk and reloads cleanly on demand
    assert cache.contains(3.65, 3.85)
    reloaded = cache.get(3.65, 3.85)
    assert reloaded is not None and np.allclose(reloaded, 2.0)
    assert len(cache.memory_cache) == 2


def test_feasible_window_filter_and_share_artifacts_roundtrip(synthetic_bundle, tmp_path):
    """Verify --feasible-only window filtering and SHA-256 verified .zip pack/unpack round-trip."""
    import importlib.util
    import pickle
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]

    def _load_script(name: str):
        spec = importlib.util.spec_from_file_location(name, repo_root / "scripts" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    build_cache_mod = _load_script("build_cache")
    share_mod = _load_script("share_artifacts")

    # Mask < 3.85 V on all cycles of cell 0 -> windows starting below 3.85 V cannot reach 95% on all cells,
    # except on the single LOCO fold that holds out cell 0! So mask on 2 cells so NO LOCO fold covers < 3.85 V.
    for cid in synthetic_bundle.cell_ids[:2]:
        for c in synthetic_bundle.cycles:
            if c.cell_id == cid:
                c.q_norm[c.v_grid < 3.85 - 1e-6] = np.nan

    all_wins = enumerate_quantized_windows(3.60, 4.10, 0.15, 10)
    kept = build_cache_mod.filter_feasible_windows(
        "nasa", synthetic_bundle.cycles, synthetic_bundle.cell_ids, all_wins, min_cell_coverage=0.95
    )
    assert 0 < len(kept) < len(all_wins)
    assert all(vs >= 3.85 - 1e-6 for vs, _ in kept)

    # Test pack_artifacts + unpack_artifacts SHA-256 round-trip
    src_root = tmp_path / "sender"
    proc_dir = src_root / "data" / "processed"
    cache_dir = src_root / "data" / "cache" / "nasa"
    proc_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    with open(proc_dir / "nasa.pkl", "wb") as f:
        pickle.dump(synthetic_bundle, f)
    (proc_dir / "nasa_qc_report.md").write_text("# QC\n", encoding="utf-8")
    WindowFeatureCache(cache_dir=cache_dir, enable_disk=True).get_or_compute_bundle(3.85, 4.05, synthetic_bundle.cycles)

    archive_path = tmp_path / "shared.zip"
    manifest_packed = share_mod.pack_artifacts(archive_path, root=src_root, datasets=["nasa"])
    assert len(manifest_packed) == 3

    dst_root = tmp_path / "receiver"
    manifest_unpacked = share_mod.unpack_artifacts(archive_path, root=dst_root)
    assert manifest_unpacked == manifest_packed
    assert (dst_root / "data" / "processed" / "nasa.pkl").exists()
    assert (dst_root / "data" / "cache" / "nasa" / "window_3850_4050.npz").exists()
