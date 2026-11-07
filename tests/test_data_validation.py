import numpy as np
import pandas as pd
import pytest

from src.data_validation import (
    data_validation,
    save_processed_data,
    validate_date_range,
)


def make_raw_candle(date):
    open_time = pd.Timestamp(date, tz="UTC")
    close_time = (
        open_time
        + pd.Timedelta(days=1)
        - pd.Timedelta(milliseconds=1)
    )

    return [
        int(open_time.timestamp() * 1000),
        "100.0",
        "110.0",
        "90.0",
        "105.0",
        "10.0",
        int(close_time.timestamp() * 1000),
        "1000.0",
        50,
        "5.0",
        "500.0",
        "0",
    ]


def test_data_validation_requires_raw_data_list():
    invalid_raw_data = pd.DataFrame(
        {"value": [1]}
    )

    with pytest.raises(
        ValueError,
        match="Raw data must be a list of candles",
    ):
        data_validation(
            invalid_raw_data,
            start="2024-01-01",
            end="2024-01-03",
        )


def test_data_validation_rejects_empty_list():
    with pytest.raises(
        ValueError,
        match="No data received",
    ):
        data_validation(
            [],
            start="2024-01-01",
            end="2024-01-03",
        )


def test_data_validation_rejects_row_with_wrong_field_count():
    malformed_candle = make_raw_candle(
        "2024-01-01"
    )[:-1]

    with pytest.raises(
        ValueError,
        match="Each row must contain exactly 12 values",
    ):
        data_validation(
            [malformed_candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_data_validation_accepts_valid_daily_candles():
    raw_data = [
        make_raw_candle("2024-01-01"),
        make_raw_candle("2024-01-02"),
    ]

    result = data_validation(
        raw_data,
        start="2024-01-01",
        end="2024-01-03",
    )

    expected_index = pd.to_datetime(
        ["2024-01-01", "2024-01-02"],
        utc=True,
    )

    assert result.index.tolist() == expected_index.tolist()
    assert len(result) == 2


def test_validate_date_range_accepts_complete_daily_index():
    dates = pd.date_range(
        start="2024-01-01",
        end="2024-01-03",
        freq="D",
        tz="UTC",
        inclusive="left",
    )

    df = pd.DataFrame(index=dates)

    validate_date_range(
        df,
        start="2024-01-01",
        end="2024-01-03",
    )


@pytest.mark.parametrize(
    "field_index",
    [1, 2, 3, 4, 5],
    ids=["open", "high", "low", "close", "volume"],
)
def test_data_validation_rejects_missing_ohlcv(
    field_index,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = None

    with pytest.raises(
        ValueError,
        match="Found missing value in OHLCV",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


@pytest.mark.parametrize(
    "field_index",
    [0, 6],
    ids=["open_time", "close_time"],
)
def test_data_validation_rejects_missing_timestamp(
    field_index,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = None

    with pytest.raises(
        ValueError,
        match="Found missing timestamp",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_validate_date_range_rejects_missing_date():
    dates = pd.to_datetime(
        ["2024-01-01"],
        utc=True,
    )
    df = pd.DataFrame(index=dates)

    with pytest.raises(ValueError, match="Found missing dates"):
        validate_date_range(
            df,
            start="2024-01-01",
            end="2024-01-03",
        )


def test_validate_date_range_rejects_unexpected_date():
    dates = pd.to_datetime(
        [
            "2024-01-01",
            "2024-01-02",
            "2024-01-03",
        ],
        utc=True,
    )
    df = pd.DataFrame(index=dates)

    with pytest.raises(ValueError, match="Found unexpected dates"):
        validate_date_range(
            df,
            start="2024-01-01",
            end="2024-01-03",
        )


@pytest.mark.parametrize(
    ("field_index", "expected_message"),
    [
        (0, "Found duplicate open_time"),
        (6, "Found duplicate close_time"),
    ],
    ids=["open_time", "close_time"],
)
def test_data_validation_rejects_duplicate_timestamp(
    field_index,
    expected_message,
):
    first_candle = make_raw_candle("2024-01-01")
    second_candle = make_raw_candle("2024-01-02")

    second_candle[field_index] = first_candle[
        field_index
    ]

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        data_validation(
            [first_candle, second_candle],
            start="2024-01-01",
            end="2024-01-03",
        )


@pytest.mark.parametrize(
    "field_index",
    [1, 2, 3, 4, 5],
    ids=["open", "high", "low", "close", "volume"],
)
def test_data_validation_rejects_non_numeric_ohlcv(
    field_index,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = "not-a-number"

    with pytest.raises(
        ValueError,
        match="OHLCV must be numeric",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


@pytest.mark.parametrize(
    "field_index",
    [1, 2, 3, 4, 5],
    ids=["open", "high", "low", "close", "volume"],
)
@pytest.mark.parametrize(
    "invalid_value",
    [np.inf, -np.inf],
    ids=["positive_infinity", "negative_infinity"],
)
def test_data_validation_rejects_infinite_ohlcv(
    field_index,
    invalid_value,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = invalid_value

    with pytest.raises(
        ValueError,
        match="OHLCV must be finite",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


@pytest.mark.parametrize(
    "field_index",
    [1, 2, 3, 4],
    ids=["open", "high", "low", "close"],
)
@pytest.mark.parametrize(
    "invalid_price",
    [0.0, -1.0],
    ids=["zero", "negative"],
)
def test_data_validation_requires_positive_prices(
    field_index,
    invalid_price,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = invalid_price

    with pytest.raises(
        ValueError,
        match="Prices must be positive",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_data_validation_rejects_negative_volume():
    candle = make_raw_candle("2024-01-01")
    candle[5] = -1.0

    with pytest.raises(
        ValueError,
        match="Volume must be non-negative",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_data_validation_accepts_zero_volume():
    candle = make_raw_candle("2024-01-01")
    candle[5] = 0.0

    result = data_validation(
        [candle],
        start="2024-01-01",
        end="2024-01-02",
    )

    assert result["volume"].iloc[0] == 0.0


@pytest.mark.parametrize(
    (
        "field_index",
        "invalid_value",
        "expected_message",
    ),
    [
        (
            2,
            104.0,
            "High must be the highest price",
        ),
        (
            3,
            101.0,
            "Low must be the lowest price",
        ),
    ],
    ids=["high_too_low", "low_too_high"],
)
def test_data_validation_rejects_invalid_ohlc_relationship(
    field_index,
    invalid_value,
    expected_message,
):
    candle = make_raw_candle("2024-01-01")
    candle[field_index] = invalid_value

    with pytest.raises(
        ValueError,
        match=expected_message,
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_data_validation_rejects_invalid_daily_close_time():
    candle = make_raw_candle("2024-01-01")

    invalid_close_time = pd.Timestamp(
        "2024-01-01 12:00:00",
        tz="UTC",
    )
    candle[6] = int(
        invalid_close_time.timestamp() * 1000
    )

    with pytest.raises(
        ValueError,
        match="Invalid close_time for daily candle",
    ):
        data_validation(
            [candle],
            start="2024-01-01",
            end="2024-01-02",
        )


def test_data_validation_rejects_unclosed_candle():
    future_open_time = (
        pd.Timestamp.now(tz="UTC").normalize()
        + pd.Timedelta(days=1)
    )
    future_end_time = (
        future_open_time
        + pd.Timedelta(days=1)
    )

    start = future_open_time.strftime("%Y-%m-%d")
    end = future_end_time.strftime("%Y-%m-%d")

    candle = make_raw_candle(start)

    with pytest.raises(
        ValueError,
        match="Found candle that has not closed yet",
    ):
        data_validation(
            [candle],
            start=start,
            end=end,
        )


def test_data_validation_sorts_candles_by_open_time():
    later_candle = make_raw_candle("2024-01-02")
    earlier_candle = make_raw_candle("2024-01-01")

    result = data_validation(
        [later_candle, earlier_candle],
        start="2024-01-01",
        end="2024-01-03",
    )

    expected_index = pd.to_datetime(
        [
            "2024-01-01",
            "2024-01-02",
        ],
        utc=True,
    )

    assert result.index.equals(expected_index)


def test_save_processed_data_writes_expected_csv(tmp_path):
    dates = pd.to_datetime(
        ["2024-01-01", "2024-01-02"],
        utc=True,
    ).rename("open_time")
    df = pd.DataFrame(
        {"close": [100.0, 105.0]},
        index=dates,
    )

    saved_path = save_processed_data(
        df=df,
        symbol="BTCUSDT",
        interval="1d",
        start="2019-01-01",
        end="2026-01-01",
        output_dir=tmp_path,
    )

    expected_path = tmp_path / "btcusdt_1d_2019-01-01_2026-01-01.csv"

    assert saved_path == expected_path
    assert saved_path.exists()

    saved_df = pd.read_csv(
        saved_path,
        index_col="open_time",
        parse_dates=["open_time"],
    )

    pd.testing.assert_frame_equal(
        saved_df,
        df,
        check_freq=False,
    )
