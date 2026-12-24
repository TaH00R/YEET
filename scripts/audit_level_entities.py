import argparse
from collections import Counter
from pathlib import Path

from inspect_level_metadata import BytecodeReader, decode


class StaticTableAnalyzer:
    def __init__(self, prototype):
        self.instructions = prototype["instructions"]
        self.constants = prototype["constants"]
        self.registers = {}
        self.globals = {}

    def rk(self, value):
        if value & 0x100:
            return self.constants[value & 0xFF]

        return self.registers.get(value)

    def analyze(self):
        pc = 0

        while pc < len(self.instructions):
            instruction = self.instructions[pc]

            pc += 1

            opcode = instruction & 0x3F

            a = (instruction >> 6) & 0xFF
            c = (instruction >> 14) & 0x1FF
            b = (instruction >> 23) & 0x1FF

            bx = (instruction >> 14) & 0x3FFFF

            if opcode == 0:
                self.registers[a] = self.registers.get(b)

            elif opcode == 1:
                self.registers[a] = self.constants[bx]

            elif opcode == 2:
                self.registers[a] = bool(b)

                if c:
                    pc += 1

            elif opcode == 3:
                for register in range(a, b + 1):
                    self.registers[register] = None

            elif opcode == 5:
                key = self.constants[bx]

                self.registers[a] = self.globals.get(key)

            elif opcode == 6:
                table = self.registers.get(b)
                key = self.rk(c)

                if isinstance(table, dict):
                    self.registers[a] = table.get(key)
                else:
                    self.registers[a] = None

            elif opcode == 7:
                key = self.constants[bx]

                self.globals[key] = self.registers.get(a)

            elif opcode == 9:
                table = self.registers.get(a)
                key = self.rk(b)
                value = self.rk(c)

                if not isinstance(table, dict):
                    raise ValueError(f"Invalid table at instruction {pc}")

                table[key] = value

            elif opcode == 10:
                self.registers[a] = {}

            elif opcode == 34:
                table = self.registers.get(a)

                if not isinstance(table, dict):
                    raise ValueError("Invalid SETLIST table")

                if b == 0:
                    raise ValueError("Dynamic SETLIST not supported")

                if c == 0:
                    c = self.instructions[pc]
                    pc += 1

                offset = (c - 1) * 50

                for index in range(1, b + 1):
                    table[offset + index] = self.registers.get(a + index)

            elif opcode == 30:
                break

            else:
                raise ValueError(f"Unsupported opcode {opcode} at instruction {pc}")

        return self.globals


def walk_tables(value, visited=None):
    if visited is None:
        visited = set()

    if not isinstance(value, dict):
        return

    identity = id(value)

    if identity in visited:
        return

    visited.add(identity)

    yield value

    for child in value.values():
        yield from walk_tables(child, visited)


def audit(source):
    reader = BytecodeReader(decode(source))

    prototype = reader.prototype()

    analyzer = StaticTableAnalyzer(prototype)

    metadata = analyzer.analyze()

    definitions = Counter()

    complete_records = 0

    records_with_position = 0
    records_with_angle = 0

    for table in walk_tables(metadata):
        definition = table.get("definition")

        if not isinstance(definition, str):
            continue

        definitions[definition] += 1

        has_position = all(
            isinstance(table.get(field), (int, float)) for field in ("x", "y")
        )

        has_angle = isinstance(
            table.get("angle"),
            (int, float),
        )

        records_with_position += has_position
        records_with_angle += has_angle

        complete_records += has_position and has_angle

    print(f"\n========== {source.name} ==========")

    print("Global metadata tables:")

    for name in sorted(metadata):
        value = metadata[name]

        if isinstance(value, dict):
            print(f"  {name}: table ({len(value)} entries)")
        else:
            print(f"  {name}: {type(value).__name__}")

    print("\nEntity definitions:")

    for name, count in sorted(definitions.items()):
        print(f"  {name:35s} {count:4d}")

    print("\nRecord coverage:")
    print(f"Object records: {sum(definitions.values())}")
    print(f"Position available: {records_with_position}")
    print(f"Angle available: {records_with_angle}")
    print(f"Complete geometry metadata: {complete_records}")

    print("\nCamera metadata:")

    for name in (
        "birdCameraData",
        "castleCameraData",
        "physicsToWorld",
    ):
        print(f"  {name}: {name in metadata}")

    return definitions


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
        try:
            audit(source)

        except ValueError as error:
            print(f"\n{source.name}: {error}")


if __name__ == "__main__":
    main()
