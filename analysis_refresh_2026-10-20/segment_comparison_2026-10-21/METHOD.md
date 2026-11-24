Compared the eight P11/P20 postcleaning5 files against the postcleaning1 versions used in the original analysis. Postcleaning6 is excluded. Header hashes match the preceding analysis snapshot.

Segments mean removed/rejected EEG time intervals, not ICA components or analysis epochs. EEGLAB boundary latency n+.5 marks the cut after n retained samples. Cumulative durations of earlier cuts are added to recover the original sample clock. Intervals are half-open [start,end). All files use 300 Hz and have equal reconstructed original durations across versions.

Exactly identical segments have both original-clock endpoints identical to the sample. New segments not identical include newly rejected cuts and cuts with moved, split, or extended boundaries. Prior segments not identical can have been restored or replaced by a differently bounded cut. These counts do not imply that all samples inside those segments differ.

To quantify actual changed time, overlapping/adjacent rejections are merged and interval-set differences are computed. Newly removed = rejected in postcleaning5 but retained previously; restored = retained in postcleaning5 but rejected previously. An extended prior cut may count as a different boundary segment but only its added portion counts as newly removed time. These comparisons do not assess signal-amplitude changes from ICA, interpolation, or filtering.

segment_comparison.csv: per-file counts and durations. all_rejected_segments.csv: every cut and its exact-match flag. changed_time_intervals.csv: the precise newly removed/restored time intervals on the original recording clock.
