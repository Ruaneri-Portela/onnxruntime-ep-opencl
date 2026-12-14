#!/usr/bin/env python3
"""Prepend existing graph value_info entries as ONNX graph outputs."""

import argparse
from pathlib import Path


def varint(value: int) -> bytes:
    result = bytearray()
    while value > 0x7F:
        result.append((value & 0x7F) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)


def fields(data: bytes):
    offset = 0
    while offset < len(data):
        start = offset
        tag = 0
        shift = 0
        while True:
            byte = data[offset]
            offset += 1
            tag |= (byte & 0x7F) << shift
            if byte < 0x80:
                break
            shift += 7
        number, wire = tag >> 3, tag & 7
        if wire == 0:
            while data[offset] & 0x80:
                offset += 1
            offset += 1
        elif wire == 1:
            offset += 8
        elif wire == 2:
            size = 0
            shift = 0
            while True:
                byte = data[offset]
                offset += 1
                size |= (byte & 0x7F) << shift
                if byte < 0x80:
                    break
                shift += 7
            value_start = offset
            offset += size
            yield number, wire, data[value_start:offset], data[start:offset]
            continue
        elif wire == 5:
            offset += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield number, wire, None, data[start:offset]


def length_field(number: int, value: bytes) -> bytes:
    return varint((number << 3) | 2) + varint(len(value)) + value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("values", nargs="+")
    args = parser.parse_args()

    model_fields = list(fields(args.source.read_bytes()))
    graph_index = next(
        i for i, (number, wire, _, _) in enumerate(model_fields)
        if number == 7 and wire == 2
    )
    graph = model_fields[graph_index][2]
    graph_fields = list(fields(graph))
    value_infos = {}
    for number, wire, value, _ in graph_fields:
        if number == 13 and wire == 2:
            name = next(
                item_value.decode()
                for item_number, item_wire, item_value, _ in fields(value)
                if item_number == 1 and item_wire == 2
            )
            value_infos[name] = value

    missing = [name for name in args.values if name not in value_infos]
    if missing:
        raise SystemExit(f"Missing graph value_info for: {', '.join(missing)}")

    outputs = [length_field(12, value_infos[name]) for name in args.values]
    rebuilt_graph = bytearray()
    inserted = False
    for number, _, _, raw in graph_fields:
        if number == 12 and not inserted:
            rebuilt_graph.extend(b"".join(outputs))
            inserted = True
        if number != 12:
            rebuilt_graph.extend(raw)
        else:
            rebuilt_graph.extend(raw)
    if not inserted:
        rebuilt_graph.extend(b"".join(outputs))

    model_fields[graph_index] = (
        7, 2, bytes(rebuilt_graph), length_field(7, bytes(rebuilt_graph))
    )
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(b"".join(raw for *_, raw in model_fields))
    print(f"Exposed {args.values} as leading outputs in {args.destination}")


if __name__ == "__main__":
    main()
