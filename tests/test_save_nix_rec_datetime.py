from datetime import datetime

import neo
import numpy as np
import quantities as pq

from spikespy.io_manager import load_file, save_state_to_nix


def test_save_state_to_nix_preserves_segment_rec_datetime_on_windows(tmp_path):
    """Regression test: neo's NixIO._write_segment uses strftime('%s'), which
    raises ValueError('Invalid format string') on Windows when segment.rec_datetime
    is set (including any segment previously loaded from NIX/OpenEphys/NWB)."""
    rec_dt = datetime(2026, 5, 1, 12, 34, 56)
    seg = neo.Segment(name="rec", rec_datetime=rec_dt)
    seg.analogsignals.append(
        neo.AnalogSignal(
            np.zeros((100, 1), dtype=np.float32),
            units=pq.V,
            sampling_rate=1000 * pq.Hz,
            name="ch0",
        )
    )

    first_path = tmp_path / "first.h5"
    save_state_to_nix(str(first_path), [], seg)

    loaded_seg, _, _, _ = load_file(str(first_path), "h5")
    assert loaded_seg.rec_datetime == rec_dt

    # Re-saving a loaded NIX segment (whose rec_datetime is a plain datetime)
    # must also succeed without raising ValueError('Invalid format string').
    second_path = tmp_path / "second.h5"
    save_state_to_nix(str(second_path), [], loaded_seg)

    reloaded_seg, _, _, _ = load_file(str(second_path), "h5")
    assert reloaded_seg.rec_datetime == rec_dt
