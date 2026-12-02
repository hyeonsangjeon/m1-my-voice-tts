import type {Ref} from "react";

import {MenuIcon, ShieldIcon} from "./Icons";

interface HeaderProps {
  drawerOpen: boolean;
  menuButtonRef: Ref<HTMLButtonElement>;
  onToggleDrawer: () => void;
}

export function Header({drawerOpen, menuButtonRef, onToggleDrawer}: HeaderProps) {
  return (
    <header className="app-header">
      <button
        ref={menuButtonRef}
        className="icon-button menu-button"
        type="button"
        aria-label={drawerOpen ? "샘플 목록 닫기" : "샘플 목록 열기"}
        aria-expanded={drawerOpen}
        aria-controls="sample-rail"
        onClick={onToggleDrawer}
      >
        <MenuIcon />
      </button>
      <div className="brand-group">
        <span className="brand">VOICE LAB</span>
        <span className="product-name">내 목소리 TTS 평가</span>
      </div>
      <div className="account-group">
        <span className="protected-label">
          <ShieldIcon />
          GitHub로 보호됨
        </span>
        <button className="account-button" type="button" aria-label="GitHub 계정 세션">
          VL
        </button>
        <ShieldIcon className="mobile-shield" />
      </div>
    </header>
  );
}
