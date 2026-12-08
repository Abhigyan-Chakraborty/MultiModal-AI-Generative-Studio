/**
 * Generates realistic offline starter studio scenes on an offscreen canvas
 * so users can immediately test selection tools & regional inpainting.
 */
export function createStarterSceneDataUrl(variant: "studio" | "courtyard"): string {
  const canvas = document.createElement("canvas");
  canvas.width = 960;
  canvas.height = 640;
  const ctx = canvas.getContext("2d");
  if (!ctx) return "";

  if (variant === "studio") {
    // Wall & atmospheric gradient
    const wallGrad = ctx.createLinearGradient(0, 0, 960, 440);
    wallGrad.addColorStop(0, "#cfd6de");
    wallGrad.addColorStop(0.55, "#b7c0ca");
    wallGrad.addColorStop(1, "#8d98a5");
    ctx.fillStyle = wallGrad;
    ctx.fillRect(0, 0, 960, 440);

    // Sunbeam window light on wall
    ctx.save();
    ctx.fillStyle = "rgba(255, 246, 224, 0.28)";
    ctx.beginPath();
    ctx.moveTo(90, 0);
    ctx.lineTo(420, 0);
    ctx.lineTo(680, 440);
    ctx.lineTo(250, 440);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // Framed artwork on wall
    ctx.fillStyle = "#2b2f36";
    ctx.fillRect(540, 82, 230, 270);
    const artGrad = ctx.createLinearGradient(556, 98, 754, 336);
    artGrad.addColorStop(0, "#1d3557");
    artGrad.addColorStop(0.6, "#457b9d");
    artGrad.addColorStop(1, "#e63946");
    ctx.fillStyle = artGrad;
    ctx.fillRect(556, 98, 198, 238);
    ctx.fillStyle = "rgba(255,255,255,0.2)";
    ctx.beginPath();
    ctx.arc(655, 195, 48, 0, Math.PI * 2);
    ctx.fill();

    // Wooden tabletop
    const tableGrad = ctx.createLinearGradient(0, 440, 0, 640);
    tableGrad.addColorStop(0, "#7c5338");
    tableGrad.addColorStop(0.4, "#5d3b26");
    tableGrad.addColorStop(1, "#3d2517");
    ctx.fillStyle = tableGrad;
    ctx.fillRect(0, 440, 960, 200);

    // Wood grain lines
    ctx.strokeStyle = "rgba(32, 18, 10, 0.25)";
    ctx.lineWidth = 2;
    for (let y = 455; y < 635; y += 18) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.bezierCurveTo(260, y - 4, 640, y + 6, 960, y - 2);
      ctx.stroke();
    }

    // Ceramic vase with soft shadow
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    ctx.beginPath();
    ctx.ellipse(360, 488, 74, 18, 0, 0, Math.PI * 2);
    ctx.fill();

    const vaseGrad = ctx.createRadialGradient(318, 360, 12, 340, 390, 110);
    vaseGrad.addColorStop(0, "#f2ede4");
    vaseGrad.addColorStop(0.55, "#c5bca9");
    vaseGrad.addColorStop(1, "#7c7364");
    ctx.fillStyle = vaseGrad;
    ctx.beginPath();
    ctx.moveTo(310, 482);
    ctx.bezierCurveTo(270, 420, 282, 340, 316, 300);
    ctx.lineTo(364, 300);
    ctx.bezierCurveTo(398, 340, 410, 420, 370, 482);
    ctx.closePath();
    ctx.fill();

    // Botanical stems
    ctx.strokeStyle = "#3a5a40";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(340, 304);
    ctx.quadraticCurveTo(322, 210, 290, 150);
    ctx.moveTo(342, 304);
    ctx.quadraticCurveTo(368, 220, 398, 170);
    ctx.stroke();

    ctx.fillStyle = "#588157";
    [
      [298, 180, -0.5],
      [318, 225, 0.4],
      [376, 200, 0.6],
      [392, 174, -0.3],
    ].forEach(([lx, ly, rot]) => {
      ctx.save();
      ctx.translate(lx, ly);
      ctx.rotate(rot);
      ctx.beginPath();
      ctx.ellipse(0, 0, 22, 10, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
  } else {
    // Sunset courtyard sky
    const sky = ctx.createLinearGradient(0, 0, 0, 420);
    sky.addColorStop(0, "#1e3a5f");
    sky.addColorStop(0.65, "#4c7296");
    sky.addColorStop(1, "#d99b66");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, 960, 420);

    // Distant hills
    ctx.fillStyle = "#334756";
    ctx.beginPath();
    ctx.moveTo(0, 360);
    ctx.quadraticCurveTo(240, 290, 480, 345);
    ctx.quadraticCurveTo(730, 390, 960, 315);
    ctx.lineTo(960, 440);
    ctx.lineTo(0, 440);
    ctx.closePath();
    ctx.fill();

    // Stone patio floor
    const floor = ctx.createLinearGradient(0, 420, 0, 640);
    floor.addColorStop(0, "#6c6f73");
    floor.addColorStop(1, "#3b3d42");
    ctx.fillStyle = floor;
    ctx.fillRect(0, 420, 960, 220);

    // Left stone pillar
    const pillar = ctx.createLinearGradient(80, 0, 250, 0);
    pillar.addColorStop(0, "#9b9386");
    pillar.addColorStop(1, "#696259");
    ctx.fillStyle = pillar;
    ctx.fillRect(80, 70, 170, 380);

    // Right bench / pedestal
    ctx.fillStyle = "#4d4a46";
    ctx.fillRect(570, 390, 260, 90);
    ctx.fillStyle = "#7a736a";
    ctx.fillRect(555, 372, 290, 22);
  }

  return canvas.toDataURL("image/png");
}
