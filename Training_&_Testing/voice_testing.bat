@echo off
set SENTENCE=Across the vast and indifferent cosmos, civilizations rise and fall like breath. Each one certain of its own permanence, each one ultimately surrendered to the silence between stars. The question was never whether we would endure, but whether we deserved to.
set MODEL5=D:\Github\Repos\AI-Assistant\Piper\training\Downloaded\It.5\en_US-stellaris-medium.onnx
set MODEL4=D:\Github\Repos\AI-Assistant\Piper\training\Downloaded\It.4\en_US-stellaris-medium.onnx
set MODEL3=D:\Github\Repos\AI-Assistant\Piper\training\Downloaded\It.3\en_US-stellaris-medium.onnx
set MODEL2=D:\Github\Repos\AI-Assistant\Piper\training\Downloaded\Iy.2\en_US-stellaris-medium.onnx
set MODEL1=D:\Github\Repos\AI-Assistant\Piper\training\Downloaded\It.1\en_US-stellaris-medium.onnx
set OUTPUT=D:\Github\Repos\AI-Assistant\Piper\training\test_output2.wav

echo %SENTENCE% | piper --model "%MODEL5%" --output_file "%OUTPUT%"

start "" "%OUTPUT%"

