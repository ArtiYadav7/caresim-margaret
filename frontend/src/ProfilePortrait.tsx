/// <reference types="vite/client" />
import { useState } from "react";

const portraits = import.meta.glob<string>("./assets/margaret.webp", { eager: true, query: "?url", import: "default" });

export function ProfilePortrait() {
  const [broken, setBroken] = useState(false);
  const portrait = portraits["./assets/margaret.webp"];
  return (
    <figure className="portrait-figure">
      <div className="portrait">
        {portrait && !broken
          ? <img src={portrait} alt="Margaret, a grey-haired older woman seated in an armchair"
              width={768} height={768} onError={() => setBroken(true)} />
          : <span aria-hidden="true">M</span>}
      </div>
      <figcaption>AI-generated portrait of a fictional resident</figcaption>
    </figure>
  );
}
