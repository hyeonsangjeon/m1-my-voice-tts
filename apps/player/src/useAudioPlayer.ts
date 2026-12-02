import {useCallback, useEffect, useRef, useState} from "react";

import {audioUrl} from "./demoAudio";

export interface AudioSource {
  objectId: string;
  durationMs: number;
}

export interface AudioPlayerState {
  objectId: string | null;
  playing: boolean;
  currentTime: number;
  duration: number;
  error: boolean;
}

const INITIAL_STATE: AudioPlayerState = {
  objectId: null,
  playing: false,
  currentTime: 0,
  duration: 0,
  error: false,
};

export function useAudioPlayer() {
  const [state, setState] = useState<AudioPlayerState>(INITIAL_STATE);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const releaseAudio = useCallback(() => {
    const current = audioRef.current;
    audioRef.current = null;
    if (current) {
      current.pause();
      current.removeAttribute("src");
      current.load();
    }
  }, []);

  useEffect(() => releaseAudio, [releaseAudio]);

  const stop = useCallback(() => {
    releaseAudio();
    setState(INITIAL_STATE);
  }, [releaseAudio]);

  const toggle = useCallback(
    async (source: AudioSource) => {
      const current = audioRef.current;
      if (current && state.objectId === source.objectId) {
        if (current.paused) {
          try {
            await current.play();
          } catch {
            setState((previous) => ({...previous, playing: false, error: true}));
          }
        } else {
          current.pause();
        }
        return;
      }

      releaseAudio();
      const audio = new Audio(audioUrl(source.objectId, source.durationMs));
      audio.preload = "metadata";
      audioRef.current = audio;
      const isCurrent = () => audioRef.current === audio;

      audio.addEventListener("play", () => {
        if (isCurrent()) {
          setState((previous) => ({...previous, playing: true, error: false}));
        }
      });
      audio.addEventListener("pause", () => {
        if (isCurrent()) {
          setState((previous) => ({...previous, playing: false}));
        }
      });
      audio.addEventListener("timeupdate", () => {
        if (isCurrent()) {
          setState((previous) => ({
            ...previous,
            currentTime: audio.currentTime,
            duration: Number.isFinite(audio.duration)
              ? audio.duration
              : source.durationMs / 1000,
          }));
        }
      });
      audio.addEventListener("ended", () => {
        if (isCurrent()) {
          setState((previous) => ({
            ...previous,
            playing: false,
            currentTime: 0,
          }));
        }
      });
      audio.addEventListener("error", () => {
        if (isCurrent()) {
          setState((previous) => ({...previous, playing: false, error: true}));
        }
      });

      setState({
        objectId: source.objectId,
        playing: false,
        currentTime: 0,
        duration: source.durationMs / 1000,
        error: false,
      });
      try {
        await audio.play();
      } catch {
        if (isCurrent()) {
          setState((previous) => ({...previous, playing: false, error: true}));
        }
      }
    },
    [releaseAudio, state.objectId],
  );

  const seek = useCallback((objectId: string, ratio: number) => {
    const audio = audioRef.current;
    if (!audio || objectId !== state.objectId || !Number.isFinite(audio.duration)) {
      return;
    }
    audio.currentTime = Math.max(0, Math.min(1, ratio)) * audio.duration;
    setState((previous) => ({...previous, currentTime: audio.currentTime}));
  }, [state.objectId]);

  return {state, toggle, seek, stop};
}
