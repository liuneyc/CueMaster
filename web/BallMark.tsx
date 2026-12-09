import type { CSSProperties } from "react";
import { ballColors } from "./model";

export function BallMark({ id }: { id: number }) {
  return (
    <span
      className={"ball-mark b" + id}
      style={{ "--ball": ballColors[id] } as CSSProperties}
    >
      {id || "白"}
    </span>
  );
}
