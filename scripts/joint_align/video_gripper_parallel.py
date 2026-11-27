"""Render source-camera and simulated-camera comparisons with measured link angles."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAMES = {"real_camera": "真机录像", "baseline": "当前全局参数 G0", "a1_only": "A1 · 独立关节",
         "b_stops": "B · A1 加行程限位", "coupled_a1": "A1 · 刚性反向联动",
         "coupled_g0": "G0 · 刚性反向联动", "coupled_150": "A1 · 弹性联动 150 /s",
         "coupled_300": "A1 · 弹性联动 300 /s", "coupled_600": "A1 · 弹性联动 600 /s",
         "coupled_pad": "A1 · 刚性联动加指面摩擦",
         "coupled_compliant_pad": "A1 · 刚性联动加柔性指面",
         "coupled_pad_e025": "刚性联动 · 指面摩擦 · 0.25 N·m",
         "coupled_pad_e08": "刚性联动 · 指面摩擦 · 0.8 N·m",
         "coupled_substeps4": "A1 · 刚性联动 · 4 个物理子步"}
WINDOWS = {"seal00": ((400, 1450), (2270, 3400)), "seal02": ((400, 1450), (2250, 3380)),
           "hammer00": ((1020, 1520), (2000, 2980))}
TITLES = {"seal00": "印章 00", "seal02": "印章 02", "hammer00": "锤子 00"}
W, H = 1472, 888
TW, TH = 720, 393


@lru_cache(maxsize=100)
def label(text, size, bold=False):
    path = "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    font = ImageFont.truetype(path, size)
    temp = Image.new("L", (800, size*2))
    draw = ImageDraw.Draw(temp)
    draw.text((0, 0), text, font=font, fill=255)
    bounds = temp.getbbox()
    return np.asarray(temp.crop(bounds)) if bounds else np.zeros((1, 1), np.uint8)


def write_label(canvas, text, pos, size=19, color=(222, 233, 237), bold=False):
    alpha = label(text, size, bold)
    x, y = pos
    roi = canvas[y:y+alpha.shape[0], x:x+alpha.shape[1]]
    if roi.shape[:2] != alpha.shape:
        raise ValueError(f"Text outside tile: {text}")
    a = alpha[:, :, None].astype(float)/255.
    roi[:] = roi*(1-a) + np.array(color)*a


def number(canvas, text, pos, size=.65, color=(227, 238, 240)):
    cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def draw_kinematics(tile, q, area=(526, 188, 178, 125)):
    x, y, w, h = area
    center = x + w/2
    def project(a, b):
        return int(round(center-a*.74)), int(round(y+h-6-b*.74))
    cv2.line(tile, project(-40, 0), project(40, 0), (116, 125, 125), 2, cv2.LINE_AA)
    for hand, sign in enumerate((1, -1)):
        p, d = q[2*hand:2*hand+2]
        start = sign*14.5
        dx, dz = sign*41.25, 36.37908
        root = start + np.cos(p)*dx + np.sin(p)*dz
        z = -np.sin(p)*dx + np.cos(p)*dz
        tip = root + np.sin(p+d)*82.27
        tip_z = z + np.cos(p+d)*82.27
        for i in range(0, 79, 8):
            cv2.line(tile, project(root, z+i), project(root,z+i+3), (140,147,147), 1, cv2.LINE_AA)
        cv2.line(tile,project(start,0),project(root,z),(154,155,151),3,cv2.LINE_AA)
        color = (158,220,62) if hand==0 else (87,181,255)
        cv2.line(tile,project(root,z),project(tip,tip_z),color,4,cv2.LINE_AA)
        cv2.circle(tile,project(root,z),3,color,-1,cv2.LINE_AA)


def image_into(tile, path, box):
    im = cv2.imread(str(path)) if path.is_file() else None
    x,y,w,h=box
    if im is None:
        write_label(tile, "该时刻无相机帧", (x+12,y+h//2),17)
        return
    tile[y:y+h,x:x+w] = cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)


def template(profile):
    tile=np.full((TH,TW,3),(35,33,28),np.uint8)
    write_label(tile,NAMES[profile],(12,11),24,bold=True)
    write_label(tile,"左腕",(12,48),15)
    write_label(tile,"头部相机",(516,48),15)
    if profile=="real_camera":
        write_label(tile,"真机记录",(524,225),19,bold=True)
        write_label(tile,"仅提供整爪开合量",(524,263),16)
        write_label(tile,"闭合反馈",(12,327),18)
    else:
        write_label(tile,"实测指节姿态",(519,187),14)
        write_label(tile,"两指夹角",(12,327),18)
        write_label(tile,"最高单指偏角",(230,327),18)
        write_label(tile,"物体抬升",(493,327),18)
    return tile


def render(root, cases, profiles, video):
    if len(profiles)!=4:
        raise ValueError("Provide four profiles for the four-panel video")
    bases=[template(p) for p in profiles]
    cmd=["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo","-pix_fmt","bgr24",
         "-s",f"{W}x{H}","-r","10","-i","-","-an","-c:v","libx264","-preset","veryfast",
         "-threads","4","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for case in cases:
            data={p:dict(np.load(root/case/p/"finger_metrics.npz")) for p in profiles if p!="real_camera"}
            ref=next(iter(data.values()))
            for a,b in WINDOWS[case]:
                for step in range(a,b+1,10):
                    frame=np.full((H,W,3),(23,22,18),np.uint8)
                    write_label(frame,TITLES[case]+"   同一真机指令回放",(12,10),25,bold=True)
                    number(frame,f"t = {step/100:5.2f} s     cmd = {ref['cmd'][step]:5.1f} %",(768,34),.78)
                    for j,profile in enumerate(profiles):
                        tile=bases[j].copy()
                        trial=root/case/profile
                        prefix="" if profile=="real_camera" else "sim_"
                        for cam,box in (("left_wrist_rgbd",(10,69,496,249)),("head_rgbd",(516,69,194,109))):
                            # Fit the source frame inside its box without stretching.
                            x,y,w,h=box; actual_w=min(w,int(h*16/9)); actual_h=round(actual_w*9/16)
                            image_into(tile, trial/f"{prefix}{cam}_{step:04}.jpg",(x+(w-actual_w)//2,y+(h-actual_h)//2,actual_w,actual_h))
                        if profile=="real_camera":
                            number(tile,f"{ref['real_grip'][step]:.1f} %",(12,379),.9)
                        else:
                            d=data[profile]
                            draw_kinematics(tile,d["q"][step])
                            number(tile,f"{d['angle'][step]:.2f} deg",(12,379),.9)
                            number(tile,f"{max(abs(d['left'][step]),abs(d['right'][step])):.2f} deg",(230,379),.83)
                            number(tile,f"{(d['xyz'][step,2]-d['xyz'][0,2])*1000:+.1f} mm",(493,379),.83)
                        x,y=10+(j%2)*732,50+(j//2)*402;frame[y:y+TH,x:x+TW]=tile
                    write_label(frame,"虚线为腕基座法线方向。彩线为两根长指的实际方向。各画面以同一物理时刻对齐。",(12,858),17)
                    proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("video",type=Path)
    parser.add_argument("--cases",nargs="+",required=True)
    parser.add_argument("--profiles",nargs=4,required=True)
    args=parser.parse_args()
    render(args.root,args.cases,args.profiles,args.video)
