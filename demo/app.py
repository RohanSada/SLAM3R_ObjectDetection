#!/usr/bin/env python3
"""Demo page: upload a video or photos of a room and see the detected objects in 3D. Everything runs on this computer.

  pip install -r requirements.txt -r demo/requirements.txt
  python demo/app.py                    then open http://127.0.0.1:7860

The first start downloads the model weights (2.9 GB).
"""
import argparse, html, os, re, sys, tempfile
from pathlib import Path

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')     # no usage statistics are sent
import gradio as gr

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'inference'), str(REPO / 'demo')]
import infer
from scene3d import save_glb

INTRO = """# 3D object detection in a room
Upload a video or photos of a room. The model finds 17 kinds of furniture and appliances and puts a 3D box around each one.
Your files stay on this computer."""
TIPS = """**For good results:** film one room for 10 to 60 seconds, move slowly, and keep furniture in the middle of the picture.
The model only sees the middle square of each frame."""
CLASSES = 'Finds: ' + ', '.join(c.replace('_', '/') for c in infer.D.ARKIT_CLASSES) + '.'


def show(res, min_score):
    """Result -> 3D file, table, summary."""
    objects = infer.room_objects(res, min_score)
    colour = lambda o: infer.COLOURS[infer.D.CLS2IDX[o['class']]]
    folder = Path(tempfile.mkdtemp(prefix='room_'))
    glb = str(folder / 'room.glb')
    size = save_glb(res['points'], res['colours'], [(o['corners'], colour(o)) for o in objects], glb)
    infer.save_json(res, folder / 'boxes.json', object_score=min_score)
    rows = ''.join(f'<tr><td><span style="display:inline-block;width:14px;height:14px;border-radius:3px;background:rgb{colour(o)}"></span></td>'
                   f'<td>{o["class"].replace("_", "/")}</td><td>{max(o["size"][:2]):.2f} × {min(o["size"][:2]):.2f} × {o["size"][2]:.2f}</td><td>{o["score"]:.2f}</td></tr>'
                   for o in objects)
    table = (f'<table style="width:100%"><thead><tr><th></th><th>Object</th><th>Length × width × height (m)</th><th>Score</th></tr></thead>'
             f'<tbody>{rows}</tbody></table>') if objects else '<p>No objects at this score. Try a lower minimum score.</p>'
    notes = ''.join(f'\n\n⚠️ {html.escape(w)}' for w in res['warnings'])
    text = f'### {len(objects)} object{"" if len(objects) == 1 else "s"} found in {len(res["frames"])} frames{notes}'
    return gr.update(value=glb, camera_position=(60, 35, 1.1 * size)), table, gr.update(value=text, min_height=40), [glb, str(folder / 'boxes.json')]


def gallery(res):
    """The frames in which something was found."""
    some = [f for f in res['frames'] if (f['scores'] >= infer.FRAME_SCORE).any()]
    return [(infer.draw(f), f'{float(f["name"][:-1]):g} s' if re.fullmatch(r'[0-9.]+s', f['name']) else f['name']) for f in some]


def build(det, downloads):
    def finish(work, min_score):
        """Run one detection and fill the page."""
        try:
            res = work()
        except infer.InputError as e:
            raise gr.Error(str(e), duration=None, print_exception=False)
        det.free()
        room, table, text, files = show(res, min_score)
        return res, room, table, text, gallery(res), files, gr.update(visible=True)

    def from_video(path, every, min_score, progress=gr.Progress()):
        if not path:
            raise gr.Error('Choose a video first.', print_exception=False)
        return finish(lambda: det.ordinary(*infer.read_video(path, every), 'video', lambda done, text: progress(done, desc=text)), min_score)

    def from_photos(paths, min_score, progress=gr.Progress()):
        paths = sorted(paths or [], key=lambda p: Path(p).name)
        return finish(lambda: det.ordinary(*infer.read_photos(paths), 'photos', lambda done, text: progress(done, desc=text)), min_score)

    def from_arkit(video_id, every, min_score, progress=gr.Progress()):
        video_id = (video_id or '').strip()
        if not video_id.isdigit():                         # an id only: visitors must not be able to name files on this computer
            raise gr.Error('Enter an ARKitScenes video id, for example 42446137.', print_exception=False)
        progress(0, desc='Downloading the video if needed')
        return finish(lambda: infer.detect(det, video_id, downloads, every, progress=lambda done, text: progress(done, desc=text)), min_score)

    def rescore(res, min_score):
        return show(res, min_score) if res else (gr.skip(),) * 4

    with gr.Blocks(title='3D object detection', theme=gr.themes.Soft(font=[gr.themes.Font('system-ui'), gr.themes.Font('sans-serif')], font_mono=[gr.themes.Font('monospace')])) as page:
        result = gr.State()
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with gr.Tab('Video'):
                    video = gr.Video(label='Video of a room', sources=['upload'], height=300)
                    video_btn = gr.Button('Find objects', variant='primary')
                with gr.Tab('Photos'):
                    photos = gr.File(label='3 or more overlapping photos, in name order', file_count='multiple', file_types=list(infer.PHOTO_TYPES), height=180)
                    preview = gr.Gallery(label='Preview', columns=4, height=160, visible=False)
                    photo_btn = gr.Button('Find objects', variant='primary')
                with gr.Tab('ARKitScenes'):
                    arkit_id = gr.Textbox(label='ARKitScenes video id', placeholder='42446137',
                                          info='Downloaded from Apple (40-350 MB). Uses the recorded camera path, so the boxes are more exact.')
                    arkit_btn = gr.Button('Find objects', variant='primary')
                min_score = gr.Slider(0.05, 0.8, infer.OBJECT_SCORE, step=0.05, label='Minimum score', info='Lower shows more objects, with more mistakes. Updates the 3D room and the table.')
                every = gr.Slider(0.25, 3, 1, step=0.25, label='Seconds between frames', info='For videos. Use a lower value if the camera moves fast; it takes longer.')
                gr.Markdown(TIPS + '\n\n' + CLASSES)
            with gr.Column(scale=2, min_width=480):
                summary = gr.Markdown('### Results appear here\nA one-minute video takes one to three minutes on a recent Mac.', min_height=110)
                with gr.Column(visible=False) as output:
                    room = gr.Model3D(label='The room in 3D: drag to turn, scroll to zoom', height=480, clear_color=(0.93, 0.94, 0.96, 1.0))
                    table = gr.HTML()
                    pictures = gr.Gallery(label='Frames in which objects were found', columns=4, height=420, object_fit='contain')
                    files = gr.File(label='Download', file_count='multiple')
        outputs = [result, room, table, summary, pictures, files, output]
        photos.change(lambda p: gr.update(value=p, visible=bool(p)), photos, preview)
        video_btn.click(from_video, [video, every, min_score], outputs, concurrency_id='model', concurrency_limit=1)
        photo_btn.click(from_photos, [photos, min_score], outputs, concurrency_id='model', concurrency_limit=1)
        arkit_btn.click(from_arkit, [arkit_id, every, min_score], outputs, concurrency_id='model', concurrency_limit=1)
        min_score.release(rescore, [result, min_score], [room, table, summary, files])
    return page


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weights', type=Path, default=Path.home() / 'arkit_weights', help='folder for the downloaded weights')
    p.add_argument('--model', type=Path, help='trained model.pt (default: the published one)')
    p.add_argument('--device', help='cuda, mps (Apple GPU) or cpu; default: the best one available')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--local-network', action='store_true', help='let other devices on your network open the page, for example your phone')
    a = p.parse_args()
    try:
        det = infer.RoomDetector(a.weights, a.model, a.device)
    except infer.InputError as e:
        sys.exit(str(e))
    print(f'model ready on {det.dev}', flush=True)
    build(det, REPO / 'outputs').launch(server_name='0.0.0.0' if a.local_network else '127.0.0.1', server_port=a.port, share=False)


if __name__ == '__main__':
    main()
