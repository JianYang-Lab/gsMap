import h5py
import pytest

from gsMap.config.utils import get_anndata_shape


@pytest.mark.parametrize("encoding", ["dataset", "categorical", "nullable-string-array"])
def test_index_length_counts_rows_not_distinct_labels(tmp_path, encoding):
    path = tmp_path / "sample.h5ad"
    with h5py.File(path, "w") as handle:
        handle.attrs["encoding-type"] = "anndata"
        for axis, length in (("obs", 7), ("var", 3)):
            group = handle.create_group(axis)
            group.attrs["_index"] = "labels"
            if encoding == "dataset":
                group.create_dataset("labels", shape=(length,))
            else:
                labels = group.create_group("labels")
                labels.attrs["encoding-type"] = encoding
                if encoding == "categorical":
                    labels.create_dataset("codes", shape=(length,))
                    labels.create_dataset("categories", shape=(2,))
                else:
                    labels.create_dataset("values", shape=(length,))
                    labels.create_dataset("mask", shape=(length,))
    assert get_anndata_shape(path) == (7, 3)
