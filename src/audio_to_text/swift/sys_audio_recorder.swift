// sys_audio_recorder — record everything the Mac is playing (system audio) to a WAV file.
//
// Uses ScreenCaptureKit, so no virtual audio driver (BlackHole, Soundflower...) is needed.
// The first run requires "Screen & System Audio Recording" permission for the app that
// launched this tool (Terminal, iTerm, VS Code...).
//
// Usage:  sys_audio_recorder --output FILE.wav [--sample-rate 16000]
//
// Protocol (stdout, one message per line):
//   READY             capture started, waiting for the first audio buffer
//   STARTED <epoch>   first audio buffer received (unix time, seconds)
//   LEVEL <peak>      peak amplitude 0...1 since the previous LEVEL line (every ~0.5 s)
//   STOPPED           file finalised, process is about to exit
// Errors go to stderr as "ERROR: ..." with a non-zero exit code (2 = permission denied).
//
// Stop with SIGINT or SIGTERM.

import AVFoundation
import CoreMedia
import Foundation
import ScreenCaptureKit

func emit(_ line: String) {
    print(line)
    fflush(stdout)
}

func fail(_ message: String, code: Int32 = 1) -> Never {
    FileHandle.standardError.write(Data("ERROR: \(message)\n".utf8))
    exit(code)
}

final class AudioWriter: NSObject, SCStreamOutput, SCStreamDelegate {
    private let url: URL
    private let sampleRate: Double
    private var file: AVAudioFile?
    private var gotFirstBuffer = false
    private var peak: Float = 0
    private var lastLevelEmit = Date()

    init(url: URL, sampleRate: Double) {
        self.url = url
        self.sampleRate = sampleRate
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio, sampleBuffer.isValid, sampleBuffer.numSamples > 0,
              let pcm = makePCMBuffer(sampleBuffer) else { return }

        do {
            if file == nil {
                // Create the file lazily so the on-disk writer matches the incoming buffer layout.
                let settings: [String: Any] = [
                    AVFormatIDKey: kAudioFormatLinearPCM,
                    AVSampleRateKey: pcm.format.sampleRate,
                    AVNumberOfChannelsKey: pcm.format.channelCount,
                    AVLinearPCMBitDepthKey: 16,
                    AVLinearPCMIsFloatKey: false,
                    AVLinearPCMIsBigEndianKey: false,
                ]
                file = try AVAudioFile(
                    forWriting: url, settings: settings,
                    commonFormat: pcm.format.commonFormat, interleaved: pcm.format.isInterleaved)
            }
            try file?.write(from: pcm)
        } catch {
            fail("could not write audio: \(error.localizedDescription)")
        }

        if !gotFirstBuffer {
            gotFirstBuffer = true
            emit("STARTED \(Date().timeIntervalSince1970)")
        }
        track(pcm)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        fail("capture stopped unexpectedly: \(error.localizedDescription)")
    }

    /// Flush and close the file. Must be called on the same queue that delivers buffers.
    func close() {
        file = nil
    }

    private func makePCMBuffer(_ sampleBuffer: CMSampleBuffer) -> AVAudioPCMBuffer? {
        guard let desc = sampleBuffer.formatDescription,
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(desc) else { return nil }
        var asbd = asbdPtr.pointee
        guard let format = AVAudioFormat(streamDescription: &asbd) else { return nil }
        let frames = AVAudioFrameCount(sampleBuffer.numSamples)
        guard let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames) else { return nil }
        pcm.frameLength = frames
        let status = CMSampleBufferCopyPCMDataIntoAudioBufferList(
            sampleBuffer, at: 0, frameCount: Int32(frames), into: pcm.mutableAudioBufferList)
        return status == noErr ? pcm : nil
    }

    private func track(_ pcm: AVAudioPCMBuffer) {
        if let data = pcm.floatChannelData {
            let n = Int(pcm.frameLength)
            for c in 0..<Int(pcm.format.channelCount) {
                for i in 0..<n { peak = max(peak, abs(data[c][i])) }
            }
        }
        if Date().timeIntervalSince(lastLevelEmit) >= 0.5 {
            emit("LEVEL \(min(peak, 1))")
            peak = 0
            lastLevelEmit = Date()
        }
    }
}

// MARK: - Argument parsing

var outputPath: String?
var sampleRate = 16000
var args = CommandLine.arguments.dropFirst().makeIterator()
while let arg = args.next() {
    switch arg {
    case "--output": outputPath = args.next()
    case "--sample-rate": sampleRate = Int(args.next() ?? "") ?? 16000
    default: fail("unknown argument \(arg)")
    }
}
guard let outputPath else { fail("usage: sys_audio_recorder --output FILE.wav [--sample-rate 16000]") }

let writer = AudioWriter(url: URL(fileURLWithPath: outputPath), sampleRate: Double(sampleRate))
let queue = DispatchQueue(label: "sys-audio-recorder.samples")
var activeStream: SCStream?

// MARK: - Start capture

Task {
    do {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let display = content.displays.first else { fail("no display found") }

        let config = SCStreamConfiguration()
        config.capturesAudio = true
        config.excludesCurrentProcessAudio = true
        config.sampleRate = sampleRate
        config.channelCount = 1
        // ScreenCaptureKit cannot capture audio only, so make the (unused) video as cheap as possible.
        config.width = 2
        config.height = 2
        config.minimumFrameInterval = CMTime(value: 1, timescale: 1)

        let filter = SCContentFilter(display: display, excludingWindows: [])
        let stream = SCStream(filter: filter, configuration: config, delegate: writer)
        try stream.addStreamOutput(writer, type: .audio, sampleHandlerQueue: queue)
        try await stream.startCapture()
        activeStream = stream
        emit("READY")
    } catch {
        let ns = error as NSError
        if ns.domain == SCStreamErrorDomain && ns.code == SCStreamError.userDeclined.rawValue {
            fail("Screen & System Audio Recording permission denied for the terminal app. "
                 + "Enable it in System Settings > Privacy & Security, then restart the terminal.", code: 2)
        }
        fail("could not start capture: \(error.localizedDescription)")
    }
}

// MARK: - Stop on SIGINT / SIGTERM

func stopAndExit() {
    Task {
        try? await activeStream?.stopCapture()
        queue.sync { writer.close() }
        emit("STOPPED")
        exit(0)
    }
}

var signalSources: [DispatchSourceSignal] = []
for sig in [SIGINT, SIGTERM] {
    signal(sig, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
    source.setEventHandler { stopAndExit() }
    source.resume()
    signalSources.append(source)
}

dispatchMain()
