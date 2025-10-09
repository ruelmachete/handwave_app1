import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:web_socket_channel/web_socket_channel.dart';
import 'package:image/image.dart' as img;

class CameraScreen extends StatefulWidget {
  const CameraScreen({Key? key}) : super(key: key);

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _controller;
  List<CameraDescription>? _cameras;
  WebSocketChannel? _channel;

  // ⚠️ Replace with your server's IP on the same WiFi
  final String _wsUrl = 'ws://192.168.0.102:8765';

  bool _handDetected = false;
  String _prediction = 'Connecting to Server...';
  String _connectionStatus = 'Disconnected';

  final List<String> _predictionHistory = [];
  final int _smoothingWindow = 5;

  bool _sending = false;
  Timer? _sendTimer;
  final Duration _sendInterval = const Duration(milliseconds: 100);
  CameraImage? _lastImage;

  @override
  void initState() {
    super.initState();
    _initCamera();
    _initWebSocket();
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      final frontCamera = _cameras!.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras!.first,
      );

      _controller = CameraController(frontCamera, ResolutionPreset.low,
          enableAudio: false);
      await _controller!.initialize();
      if (!mounted) return;
      setState(() {});
      _startStream();
    } catch (e) {
      print('Camera initialization error: $e');
      setState(() {
        _connectionStatus = 'Camera Error';
        _prediction = 'Failed to initialize camera.';
      });
    }
  }

  void _initWebSocket() {
    try {
      _channel = WebSocketChannel.connect(Uri.parse(_wsUrl));

      _channel!.stream.listen((message) {
        try {
          final data = jsonDecode(message);
          setState(() {
            _connectionStatus = 'Connected';
            _handDetected = data['hand_detected'] ?? false;
            final pred = data['prediction'] ?? '';

            if (pred.startsWith('🚨') ||
                pred.startsWith('✋') ||
                pred.startsWith('Gathering') ||
                pred.startsWith('🔥🔥')) {
              _prediction = pred;
              _predictionHistory.clear();
            } else if (pred.isNotEmpty) {
              _predictionHistory.add(pred);
              if (_predictionHistory.length > _smoothingWindow) {
                _predictionHistory.removeAt(0);
              }
              _prediction = _mostFrequent(_predictionHistory);
            }
          });
        } catch (e) {
          print('WebSocket parse error: $e');
          setState(() {
            _prediction = 'Client Error: Invalid data from server.';
          });
        }
      }, onError: (error) {
        print('WebSocket Network Error: $error');
        setState(() {
          if (error.toString().contains('Connection refused')) {
            _connectionStatus = 'Connection Failed: Check Server IP/Port';
            _prediction = 'NETWORK ERROR: Connection Refused.';
          } else {
            _connectionStatus = 'Connection Failed: Unknown Error';
            _prediction = 'NETWORK ERROR: $error';
          }
        });
      }, onDone: () {
        print('WebSocket Closed');
        setState(() {
          _connectionStatus = 'Disconnected';
          _prediction = 'Server connection closed.';
        });
      });

      setState(() {
        _connectionStatus = 'Attempting Connection...';
      });
    } catch (e) {
      print('WebSocket Setup Error: $e');
      setState(() {
        _connectionStatus = 'Setup Error: $e';
        _prediction = 'Critical Setup Error.';
      });
    }
  }

  void _startStream() {
    if (_controller == null || !_controller!.value.isInitialized) return;

    _controller!.startImageStream((CameraImage image) {
      _lastImage = image;
    });

    _sendTimer = Timer.periodic(_sendInterval, (timer) async {
      if (_sending || _lastImage == null)
        return; // 🔥 removed "must be Connected"

      _sending = true;
      try {
        final jpg = _convertYUV420ToJpg(_lastImage!);
        final encoded = base64Encode(jpg);
        _channel?.sink
            .add(jsonEncode({'image': 'data:image/jpeg;base64,$encoded'}));
      } catch (e) {
        print('Frame send error (Client): $e');
        setState(() {
          _prediction = 'CLIENT CONVERSION FAILURE: $e';
        });
      } finally {
        _sending = false;
      }
    });
  }

  Uint8List _convertYUV420ToJpg(CameraImage image) {
    final width = image.width;
    final height = image.height;
    final img.Image imgImage = img.Image(width: width, height: height);

    final yPlane = image.planes[0].bytes;
    final uPlane = image.planes[1].bytes;
    final vPlane = image.planes[2].bytes;
    final uvRowStride = image.planes[1].bytesPerRow;
    final uvPixelStride = image.planes[1].bytesPerPixel ?? 1;

    for (int y = 0; y < height; y++) {
      for (int x = 0; x < width; x++) {
        final uvIndex = uvPixelStride * (x ~/ 2) + uvRowStride * (y ~/ 2);
        final yIndex = y * image.planes[0].bytesPerRow + x;

        final yVal = yPlane[yIndex].toInt();
        final uVal = uPlane[uvIndex].toInt();
        final vVal = vPlane[uvIndex].toInt();

        int r = (yVal + 1.402 * (vVal - 128)).round().clamp(0, 255);
        int g = (yVal - 0.344136 * (uVal - 128) - 0.714136 * (vVal - 128))
            .round()
            .clamp(0, 255);
        int b = (yVal + 1.772 * (uVal - 128)).round().clamp(0, 255);

        imgImage.setPixelRgba(x, y, r, g, b, 255);
      }
    }
    return Uint8List.fromList(img.encodeJpg(imgImage, quality: 70));
  }

  void _retryPrediction() {
    setState(() {
      _handDetected = false;
      _prediction = 'Retrying...';
      _predictionHistory.clear();
      _channel?.sink.close();
      _initWebSocket();
    });
  }

  String _mostFrequent(List<String> list) {
    final freq = <String, int>{};
    for (var e in list) freq[e] = (freq[e] ?? 0) + 1;
    if (freq.isEmpty) return '';
    return freq.entries.reduce((a, b) => a.value > b.value ? a : b).key;
  }

  @override
  void dispose() {
    _sendTimer?.cancel();
    _controller?.stopImageStream();
    _controller?.dispose();
    _channel?.sink.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_controller == null || !_controller!.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    Color statusColor;
    if (_connectionStatus == 'Connected') {
      statusColor = _handDetected ? Colors.green : Colors.yellow.shade800;
    } else if (_connectionStatus.contains('Failed') ||
        _connectionStatus.contains('Disconnected') ||
        _connectionStatus.contains('Error')) {
      statusColor = Colors.red;
    } else {
      statusColor = Colors.blue;
    }

    final predictionStyle = TextStyle(
        fontSize: 24,
        fontWeight: FontWeight.bold,
        color: _prediction.startsWith('🚨') || _prediction.startsWith('🔥🔥')
            ? Colors.red
            : Colors.black);

    return Scaffold(
      appBar: AppBar(title: const Text('HandWave Translator')),
      body: SingleChildScrollView(
        child: Column(
          children: [
            Padding(
              padding: const EdgeInsets.all(8.0),
              child: Text(
                'Status: $_connectionStatus',
                style: TextStyle(fontSize: 16, color: statusColor),
              ),
            ),
            Container(
              margin: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                border: Border.all(color: statusColor, width: 5.0),
              ),
              child: AspectRatio(
                aspectRatio: _controller!.value.aspectRatio,
                child: CameraPreview(_controller!),
              ),
            ),
            const SizedBox(height: 20),
            Text(
              _prediction,
              style: predictionStyle,
              textAlign: TextAlign.center,
            ),
            const SizedBox(height: 20),
            ElevatedButton(
                onPressed: _retryPrediction,
                child: const Text('Retry Connection / Reset')),
          ],
        ),
      ),
    );
  }
}
