from ai.parsers.redd_parser import ReddNilmParser, ReddNilmParserConfig

if __name__ == "__main__":
    config = ReddNilmParserConfig(
        sample_rate_hz=1.0,      # 1 рядок = 1 секунда
        active_threshold_w=10.0, # поріг активності приладу
        houses=(1, 2, 6)         # можна додати 3,4,5 якщо захочеш
    )

    parser = ReddNilmParser(
        raw_path="data/raw/redd",
        processed_path="data/processed",
        config=config,
    )

    parser.parse_all_houses()
