# Changelog

All notable changes to RedCastle Crosslabel are documented here.

## 0.1.1

- Detect JSON now includes a top-level `"offset_unit": "codepoint"`. `start` and `end` are unchanged Unicode code-point indexes (Python `str` indexes).
- Each span also includes `start_utf16` and `end_utf16` (JavaScript `String.prototype.slice` indexes) and `start_utf8` and `end_utf8` (UTF-8 byte indexes). A character above U+FFFF, such as an emoji, counts as one code point and two UTF-16 code units.
- Thanks to community feedback on X.

## 0.1.0

- Initial public release.
