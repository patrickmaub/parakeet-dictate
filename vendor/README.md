Patched PortAudio build (upstream PR #1175: CoreAudio Pa_StopStream deadlock fix,
see github.com/PortAudio/portaudio/issues/1174).

libportaudio.dylib          <- what main.py loads (copy of the pr1175 build)
libportaudio-19.8-pr1175.dylib  bookkeeping copy of the patched build
libportaudio-19.7.0-stock.dylib the sounddevice wheel binary, for reverting

main.py points sounddevice here via a find_library override before import;
without vendor/libportaudio.dylib it falls back to normal resolution
(Homebrew portaudio, then the wheel binary).
