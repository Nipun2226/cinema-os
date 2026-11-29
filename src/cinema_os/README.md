# CINEMA OS Python package

The initial package contains a deliberately small local media-inspection command.

It can report:
- File name, extension, resolved path, and byte size
- An optional SHA-256 digest
- Technical stream/container metadata through FFmpeg's `ffprobe`, when installed

It does **not** currently perform AI-based scene understanding, shot detection, cinematography analysis, or video generation.
