import argparse
import re
import shutil
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

KEY = b"USCaPQpA4TSNVxMI1v9SK9UC0yZuAnb2"

HEADER = bytes.fromhex("1b 4c 75 61 51 00 01 04 04 04 04 00")

ENTITY_PATTERN = re.compile(
    r"^(?:"
    r"RedBird|YellowBird|BlueBird|BlackBird|"
    r"BlackBird_Shockwave|WhiteBird|BoomerangBird|"
    r"RedBigBird|BigRedBird|GlobeBird|OrangeBird|"
    r"PinkBird|SmallPiglette|MediumPiglette|"
    r"LargePiglette|HelmetPiglette|GrandpaPiglette|"
    r"KingPiglette"
    r")(?:_\d+)?$"
)


class BytecodeReader:
    def __init__(self, data):
        if not data.startswith(HEADER):
            raise ValueError("Unsupported Lua bytecode format")

        self.data = data
        self.offset = len(HEADER)

    def read(self, size):
        if size < 0 or self.offset + size > len(self.data):
            raise ValueError("Truncated bytecode")

        result = self.data[self.offset : self.offset + size]

        self.offset += size

        return result

    def uint32(self):
        return struct.unpack("<I", self.read(4))[0]

    def float32(self):
        return struct.unpack("<f", self.read(4))[0]

    def byte(self):
        return self.read(1)[0]

    def string(self):
        length = self.uint32()

        if length == 0:
            return None

        raw = self.read(length)

        if raw[-1] != 0:
            raise ValueError("Invalid Lua string terminator")

        return raw[:-1].decode(
            "utf-8",
            errors="replace",
        )

    def constant(self):
        kind = self.byte()

        if kind == 0:
            return None

        if kind == 1:
            return bool(self.byte())

        if kind == 3:
            return self.float32()

        if kind == 4:
            return self.string()

        raise ValueError(f"Unsupported constant type: {kind}")

    def prototype(self):
        source = self.string()

        self.uint32()
        self.uint32()

        metadata = self.read(4)

        instruction_count = self.uint32()

        instructions = [self.uint32() for _ in range(instruction_count)]

        constant_count = self.uint32()

        constants = [self.constant() for _ in range(constant_count)]

        child_count = self.uint32()

        return {
            "source": source,
            "metadata": metadata,
            "instructions": instructions,
            "constants": constants,
            "child_count": child_count,
        }


def decode(source):
    result = subprocess.run(
        [
            "openssl",
            "enc",
            "-d",
            "-aes-256-cbc",
            "-K",
            KEY.hex(),
            "-iv",
            "00" * 16,
            "-in",
            str(source),
        ],
        capture_output=True,
        check=True,
    )

    sevenzip = shutil.which("7z") or shutil.which("7zz")

    if sevenzip is None:
        raise RuntimeError("7-Zip unavailable")

    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "level.7z"

        archive.write_bytes(result.stdout)

        result = subprocess.run(
            [sevenzip, "x", "-so", str(archive)],
            capture_output=True,
            check=True,
        )

        return result.stdout


def inspect(source):
    reader = BytecodeReader(decode(source))

    prototype = reader.prototype()

    constants = prototype["constants"]
    instructions = prototype["instructions"]

    entity_constants = sorted(
        {
            value
            for value in constants
            if isinstance(value, str) and ENTITY_PATTERN.fullmatch(value)
        }
    )

    assignments = Counter()

    for instruction in instructions:
        opcode = instruction & 0x3F

        if opcode != 9:
            continue

        operand_b = (instruction >> 23) & 0x1FF

        if not operand_b & 0x100:
            continue

        index = operand_b & 0xFF

        if index >= len(constants):
            continue

        key = constants[index]

        if isinstance(key, str):
            assignments[key] += 1

    entity_assignments = {
        key: count
        for key, count in assignments.items()
        if ENTITY_PATTERN.fullmatch(key)
    }

    aggregate = Counter()

    for name, count in entity_assignments.items():
        entity_type = re.sub(r"_\d+$", "", name)
        aggregate[entity_type] += count

    print(f"\n========== {source.name} ==========")
    print(f"Instructions: {len(instructions)}")
    print(f"Constants: {len(constants)}")
    print(f"Nested functions: {prototype['child_count']}")

    print("\nEntity-like constants:")

    for name in entity_constants:
        print(f"  {name}")

    print("\nCandidate entity assignment counts:")

    for name, count in sorted(aggregate.items()):
        print(f"  {name:30s}: {count}")

    print("\nCommon field identifiers:")

    for name, count in assignments.most_common(20):
        if not ENTITY_PATTERN.fullmatch(name):
            print(f"  {name:30s}: {count}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--game-dir",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    root = args.game_dir / "data/levels"

    sources = [
        root / "pack1/Level1.lua",
        root / "blackbird/BlackBird_1.lua",
        root / "eggdefender/EggDefender_1.lua",
    ]

    for source in sources:
        inspect(source)


if __name__ == "__main__":
    main()
