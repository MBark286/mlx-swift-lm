// Copyright © 2026 Apple Inc.

import Testing

@testable import MLXGuidedGeneration

/// The tracker's cleanliness and path, one row per case of the plan's table.
@Suite
struct JSONLexicalTrackerTests {

    struct Case: Sendable, CustomTestStringConvertible {
        /// Each chunk is one call to `consume`.
        var chunks: [[UInt8]]
        var cleanliness: Cleanliness
        var path: String?
        var done = false
        var lost = false
        /// Expected for the last call.
        var firstByteClosedScalar = false
        var stringInstance: Int?

        init(
            _ text: String, _ cleanliness: Cleanliness, _ path: String? = nil,
            done: Bool = false, lost: Bool = false, stringInstance: Int? = nil
        ) {
            self.init(
                chunks: [Array(text.utf8)], cleanliness, path, done: done, lost: lost,
                stringInstance: stringInstance)
        }

        init(
            chunks: [[UInt8]], _ cleanliness: Cleanliness, _ path: String? = nil,
            done: Bool = false, lost: Bool = false, firstByteClosedScalar: Bool = false,
            stringInstance: Int? = nil
        ) {
            self.chunks = chunks
            self.cleanliness = cleanliness
            self.path = path
            self.done = done
            self.lost = lost
            self.firstByteClosedScalar = firstByteClosedScalar
            self.stringInstance = stringInstance
        }

        var testDescription: String {
            chunks.map { String(decoding: $0, as: UTF8.self).debugDescription }
                .joined(separator: " + ")
        }
    }

    static let cases: [Case] = [
        Case("{", .firm, ""),
        Case(#"{"a"#, .none),
        Case(#"{"a":"#, .none),
        Case(#"{"a":"x"#, .firm, "/a"),
        Case(#"{"a":"x\"#, .none),
        Case(#"{"a":"x\u00"#, .none),
        Case(#"{"a":"\ud83d"#, .none),
        Case(#"{"a":"🐀"#, .firm, "/a"),
        Case(chunks: [Array(#"{"a":""#.utf8) + [0xC3]], .none),
        Case(#"{"a":1"#, .soft, "/a"),
        Case(#"{"a":1."#, .none),
        Case(#"{"a":1e"#, .none),
        Case(#"{"a":-"#, .none),
        Case(#"{"a":1 "#, .firm, ""),
        Case(
            chunks: [Array(#"{"a":12"#.utf8), Array(",".utf8)], .none,
            firstByteClosedScalar: true),
        Case(chunks: [Array(#"{"a":12,"#.utf8)], .none, firstByteClosedScalar: false),
        Case(#"{"a":tr"#, .none),
        Case(#"{"a":true"#, .firm, ""),
        Case("[1,[2", .soft, "/1/0"),
        Case(#"{"a/b~":""#, .firm, "/a~1b~0"),
        Case(#"{"a":1}"#, .firm, "", done: true),
        Case(#"{"a":1}x"#, .firm, done: true, lost: true),
        Case(" \t{ \"a\" \t: \n[ \r1 \t, \n2 \r] \t} \n", .firm, "", done: true),
        Case(#"{"k":"x","m":["y","z"],"n":{"o":"p"}}"#, .firm, "", done: true, stringInstance: 4),
    ]

    @Test(arguments: JSONLexicalTrackerTests.cases)
    func cleanlinessAndPath(row: Case) {
        var tracker = JSONLexicalTracker()
        var events = JSONLexicalTracker.Events()
        for chunk in row.chunks {
            events = tracker.consume(chunk)
        }
        #expect(tracker.cleanliness == row.cleanliness)
        if let path = row.path { #expect(tracker.path == path) }
        #expect(tracker.done == row.done)
        #expect(tracker.lost == row.lost)
        #expect(events.firstByteClosedScalar == row.firstByteClosedScalar)
        if let count = row.stringInstance { #expect(tracker.stringInstance == count) }

        // Byte by byte: the same end state, and never lost on the way unless expected.
        var stepwise = JSONLexicalTracker()
        for byte in row.chunks.joined() {
            stepwise.consume([byte])
            if !row.lost { #expect(!stepwise.lost, "lost after byte \(byte)") }
        }
        #expect(stepwise.cleanliness == tracker.cleanliness)
        #expect(stepwise.path == tracker.path)
        #expect(stepwise.done == tracker.done)
        #expect(stepwise.lost == tracker.lost)
        #expect(stepwise.stringInstance == tracker.stringInstance)
    }
}
