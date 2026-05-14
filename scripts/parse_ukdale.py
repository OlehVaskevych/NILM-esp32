from ai.parsers.ukdale_parser import UkDaleParser, UkDaleParserConfig

if __name__ == '__main__':
    config = UkDaleParserConfig(
        sample_rate_hz=1.0,
        active_threshold_w=10.0,
        houses=(1, 2, 3, 4, 5)
    )

    parser = UkDaleParser(
        raw_root='data/raw/ukdale',
        processed_root='data/processed',
        config=config,
    )

    parser.parse_all_houses()