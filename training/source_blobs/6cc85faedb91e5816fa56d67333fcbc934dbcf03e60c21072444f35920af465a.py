"""Skip fully consumed remote Parquet row groups on an exact HF resume.

The HF reader still owns the cursor, batching, row formatting and retry state.
Only tables it would discard are replaced with metadata-sized placeholders.
Partially consumed groups are read normally. No corpus is materialized locally.
"""
import builtins
from importlib.metadata import version


def install(dataset, state, *, label='source'):
    """Return False for unsupported readers; leave their normal resume intact."""
    import pyarrow as pa
    import pyarrow.dataset as ds

    # Private HF iterator semantics are covered by exact row/state parity tests
    # for these installed versions. Other versions use the standard reader.
    if version('datasets') != '4.5.0' or version('pyarrow') != '23.0.0':
        return False
    arrow = getattr(dataset, '_ex_iterable', None)
    saved = state.get('examples_iterable', {}) if isinstance(state, dict) else {}
    if type(arrow).__name__ != 'ArrowExamplesIterable' or saved.get('type') != 'RebatchedArrowExamplesIterable':
        return False
    previous = saved.get('previous_state') or saved.get('examples_iterable')
    if not previous or previous.get('type') != 'ArrowExamplesIterable':
        return False
    original = arrow.generate_tables_fn
    builder = getattr(original, '__self__', None)
    if (builder is None or original.__name__ != '_generate_tables'
            or type(builder).__module__ != 'datasets.packaged_modules.parquet.parquet'
            or builder.config.filters is not None or builder.config.on_bad_files != 'error'):
        return False
    files = arrow.kwargs.get('files')
    shard_idx, skip_rows = previous.get('shard_idx'), previous.get('shard_example_idx')
    if (set(arrow.kwargs) != {'files'} or not isinstance(files, list)
            or not all(isinstance(p, str) for p in files) or len(set(files)) != len(files)
            or type(shard_idx) is not int or not 0 <= shard_idx < len(files)
            or type(skip_rows) is not int or skip_rows <= 0):
        return False
    target = files[shard_idx]
    globals_ = original.__func__.__globals__
    # HF patches this function's open to perform authenticated HTTP range reads.
    open_file = globals_.get('open', builtins.open)
    Key = globals_['Key']

    def tables(files):
        if len(files) != 1 or files[0] != target:
            yield from original(files)
            return
        file_format = ds.ParquetFileFormat(default_fragment_scan_options=builder.config.fragment_scan_options)
        with open_file(target, 'rb') as f:
            fragment = file_format.make_fragment(f)
            groups = fragment.row_groups
            if not groups:
                return
            batch_size = builder.config.batch_size or groups[0].num_rows
            rows, batch_idx, skipped = 0, 0, 0
            for info, group in zip(groups, fragment.split_by_row_group()):
                if rows + info.num_rows <= skip_rows:
                    # ArrowExamplesIterable discards these before formatting.
                    # Preserve each original table's length and batch boundary.
                    for offset in range(0, info.num_rows, batch_size):
                        count = min(batch_size, info.num_rows - offset)
                        yield Key(0, batch_idx), pa.table({'__consumed_rows__': pa.nulls(count)})
                        batch_idx += 1
                    skipped += 1
                else:
                    if skipped:
                        print(f'[stream-seek] {label}: skipped {skipped} consumed Parquet row groups by metadata', flush=True)
                        skipped = 0
                    for record_batch in group.to_batches(batch_size=batch_size, columns=builder.config.columns,
                            batch_readahead=0, fragment_readahead=0):
                        yield Key(0, batch_idx), builder._cast_table(pa.Table.from_batches([record_batch]))
                        batch_idx += 1
                rows += info.num_rows
            if skipped:
                print(f'[stream-seek] {label}: skipped {skipped} consumed Parquet row groups by metadata', flush=True)
    arrow.generate_tables_fn = tables
    return True
