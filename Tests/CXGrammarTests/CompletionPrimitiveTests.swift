// Copyright © 2026 Apple Inc.
//
// Direct C-API tests for the shim's completion primitives.

import Foundation
import MLXCXGrammar
import Testing

@Suite
struct CompletionPrimitiveTests {

    /// Printable ASCII as one-byte tokens, then the stop token `</s>`.
    static let asciiVocabulary =
        (0x20 ... 0x7E).map { String(UnicodeScalar(UInt8($0))) } + ["</s>"]

    static let oneString =
        #"{"type":"object","properties":{"s":{"type":"string"}},"required":["s"],"additionalProperties":false}"#

    static func makeInfo(
        _ vocab: [String], type: XGVocabType = XG_VOCAB_TYPE_RAW, stop: Int32
    ) throws -> OpaquePointer {
        let strings = vocab.map { strdup($0) }
        defer { strings.forEach { free($0) } }
        let pointers = strings.map { UnsafePointer($0) }
        let stops = [stop]
        var info: OpaquePointer?
        let status = pointers.withUnsafeBufferPointer { vocabBuffer in
            stops.withUnsafeBufferPointer { stopBuffer in
                xg_tokenizer_info_new(
                    vocabBuffer.baseAddress, vocabBuffer.count, type,
                    stopBuffer.baseAddress, stopBuffer.count, &info)
            }
        }
        try #require(status == XG_OK)
        return try #require(info)
    }

    /// A matcher for a JSON schema, with the handles it needs.
    final class Session {
        let info: OpaquePointer
        let compiler: OpaquePointer
        let compiled: OpaquePointer
        let matcher: OpaquePointer
        let vocabSize: Int32

        init(vocab: [String], stop: Int32, schema: String) throws {
            info = try CompletionPrimitiveTests.makeInfo(vocab, stop: stop)
            vocabSize = Int32(vocab.count)
            var compilerPointer: OpaquePointer?
            try #require(xg_grammar_compiler_new(info, &compilerPointer) == XG_OK)
            compiler = try #require(compilerPointer)
            var compiledPointer: OpaquePointer?
            try #require(xg_compile_json_schema(compiler, schema, &compiledPointer) == XG_OK)
            compiled = try #require(compiledPointer)
            var matcherPointer: OpaquePointer?
            try #require(xg_matcher_new(compiled, &matcherPointer) == XG_OK)
            matcher = try #require(matcherPointer)
        }

        deinit {
            xg_matcher_free(matcher)
            xg_compiled_grammar_free(compiled)
            xg_grammar_compiler_free(compiler)
            xg_tokenizer_info_free(info)
        }

        func mask() throws -> [Int32] {
            var words = [Int32](repeating: 0, count: Int(xg_bitmask_size(vocabSize)))
            let status = words.withUnsafeMutableBufferPointer {
                xg_matcher_fill_next_token_bitmask(
                    matcher, $0.baseAddress, $0.count, vocabSize, nil)
            }
            try #require(status == XG_OK)
            return words
        }

        func accept(_ text: String) -> XGStatus {
            Array(text.utf8).withUnsafeBufferPointer { raw in
                raw.withMemoryRebound(to: CChar.self) {
                    xg_matcher_accept_string(matcher, $0.baseAddress, $0.count)
                }
            }
        }
    }

    static func decoded(_ info: OpaquePointer, _ id: Int32) -> (XGStatus, [UInt8]) {
        var bytes: UnsafePointer<CChar>?
        var length = 0
        let status = xg_tokenizer_info_decoded_token(info, id, &bytes, &length)
        guard status == XG_OK, let bytes else { return (status, []) }
        let copy = bytes.withMemoryRebound(to: UInt8.self, capacity: length) {
            Array(UnsafeBufferPointer(start: $0, count: length))
        }
        return (status, copy)
    }

    static func encode(
        _ info: OpaquePointer, _ text: String, maxTokenBytes: Int = 16,
        excluding: [Int32] = [], capacity: Int? = nil
    ) -> (XGStatus, [Int32]) {
        let bytes = Array(text.utf8)
        var ids = [Int32](repeating: -1, count: capacity ?? bytes.count)
        var count = 0
        let status = bytes.withUnsafeBufferPointer { raw in
            raw.withMemoryRebound(to: CChar.self) { input in
                excluding.withUnsafeBufferPointer { skipped in
                    ids.withUnsafeMutableBufferPointer { output in
                        xg_tokenizer_info_encode_bytes(
                            info, input.baseAddress, input.count, maxTokenBytes,
                            skipped.baseAddress, skipped.count,
                            output.baseAddress, output.count, &count)
                    }
                }
            }
        }
        return (status, Array(ids.prefix(count)))
    }

    /// An accepted string is one rollback step; a rejected one leaves no
    /// state and no history behind.
    @Test func acceptStringIsOneStepAndRejectionLeavesNoTrace() throws {
        let session = try Session(vocab: Self.asciiVocabulary, stop: 95, schema: Self.oneString)
        let start = try session.mask()

        #expect(session.accept(#"{"s":"a"#) == XG_OK)
        #expect(try session.mask() != start)
        #expect(xg_matcher_rollback(session.matcher, 1) == XG_OK)
        #expect(try session.mask() == start)

        #expect(session.accept("x") == XG_ERR_INVALID_ARG)
        #expect(session.accept(#"{"t"#) == XG_ERR_INVALID_ARG)
        #expect(try session.mask() == start)
        #expect(xg_matcher_rollback(session.matcher, 1) == XG_ERR_INTERNAL)
        #expect(session.accept("") == XG_ERR_INTERNAL)
    }

    /// Byte-fallback and multi-byte tokens decode to the bytes the matcher
    /// reads; ids outside the vocabulary are rejected.
    @Test func decodedTokenReturnsTheMatchedBytes() throws {
        let info = try Self.makeInfo(
            ["<0x41>", #""}"#, "</s>"], type: XG_VOCAB_TYPE_BYTE_FALLBACK, stop: 2)
        defer { xg_tokenizer_info_free(info) }

        #expect(Self.decoded(info, 0) == (XG_OK, [0x41]))
        #expect(Self.decoded(info, 1) == (XG_OK, Array(#""}"#.utf8)))
        #expect(Self.decoded(info, 3).0 == XG_ERR_INVALID_ARG)
        #expect(Self.decoded(info, -1).0 == XG_ERR_INVALID_ARG)
    }

    /// The longest token wins, excluded ids are skipped, and the stop token
    /// is never produced.
    @Test func encodeBytesTakesTheLongestTokenAndSkipsExcluded() throws {
        let info = try Self.makeInfo(["\"", "}", #""}"#, "a", "</s>"], stop: 4)
        defer { xg_tokenizer_info_free(info) }

        #expect(Self.encode(info, #""}"#) == (XG_OK, [2]))
        #expect(Self.encode(info, #"a"}a"#) == (XG_OK, [3, 2, 3]))
        #expect(Self.encode(info, #""}"#, excluding: [2]) == (XG_OK, [0, 1]))
        #expect(Self.encode(info, #""}"#, maxTokenBytes: 1) == (XG_OK, [0, 1]))
        #expect(Self.encode(info, "") == (XG_OK, []))

        #expect(Self.encode(info, "ab").0 == XG_ERR_INVALID_ARG)
        #expect(Self.encode(info, "</s>").0 == XG_ERR_INVALID_ARG)
        #expect(Self.encode(info, "aa", capacity: 1).0 == XG_ERR_INVALID_ARG)
    }
}
