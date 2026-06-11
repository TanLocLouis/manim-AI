from manim import *


class TransformerBlock(VGroup):
    def __init__(self, label="Transformer\nBlock", color=BLUE_E, **kwargs):
        super().__init__(**kwargs)
        self.rect = RoundedRectangle(
            width=2,
            height=0.7,
            corner_radius=0.08,
            stroke_color=BLUE_A,
            stroke_width=2,
            fill_color=color,
            fill_opacity=0.9,
        )
        self.label = Text(label, font_size=20, color=WHITE, line_spacing=0.8).move_to(self.rect)
        self.add(self.rect, self.label)


class OtherBlock(VGroup):
    def __init__(self, label="Other", color=RED_E, width=0.92, font_size=12, **kwargs):
        super().__init__(**kwargs)
        self.rect = RoundedRectangle(
            width=width,
            height=0.78,
            corner_radius=0.08,
            stroke_color=RED_A,
            stroke_width=2,
            fill_color=color,
            fill_opacity=0.95,
        )
        self.label = Text(label, font_size=font_size, color=WHITE).move_to(self.rect)
        self.add(self.rect, self.label)


def make_detail_box(label, width, height, fill_color, stroke_color, font_size, rotate_label=False):
    box = RoundedRectangle(
        width=width,
        height=height,
        corner_radius=0.05,
        stroke_color=stroke_color,
        stroke_width=2,
        fill_color=fill_color,
        fill_opacity=0.92,
    )
    text = Text(label, font_size=font_size, color=WHITE)
    if rotate_label:
        text.rotate(PI / 2)
    text.move_to(box)
    return VGroup(box, text)


def make_link(start, end, stroke_width=4):
    return Line(start.get_right(), end.get_left(), color=WHITE, stroke_width=stroke_width)


def make_reverse_u_connector(start, end, stroke_width=4):
    start_pt = start.get_right()
    end_pt = end.get_right()
    # choose a Y above both boxes (buffer keeps the connector above the details)
    y_up = max(start_pt[1], end_pt[1]) + 0.6
    mid_start = [start_pt[0], y_up, 0]
    mid_end = [end_pt[0], y_up, 0]
    seg1 = Line(start_pt, mid_start, color=WHITE, stroke_width=stroke_width)
    seg2 = Line(mid_start, mid_end, color=WHITE, stroke_width=stroke_width)
    seg3 = Line(mid_end, end_pt, color=WHITE, stroke_width=stroke_width)
    return VGroup(seg1, seg2, seg3)


class TransformerTypeOne(VGroup):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        rms = make_detail_box("RMS Norm", 0.55, 1.28, YELLOW_E, YELLOW_A, 16, rotate_label=True)
        self.rms_block = rms

        # Begin QKV Pro
        q = make_detail_box("Q Proj", 0.7, 0.3, GREY_BROWN, GREY_B, 10)
        k = make_detail_box("K Proj", 0.7, 0.3, GREY_BROWN, GREY_B, 10)
        v = make_detail_box("V Proj", 0.7, 0.3, GREY_BROWN, GREY_B, 10)

        rope_q = make_detail_box("RoPE", 0.34, 0.3, BLUE_E, BLUE_A, 7, rotate_label=True)
        rope_k = make_detail_box("RoPE", 0.34, 0.3, BLUE_E, BLUE_A, 7, rotate_label=True)
        q_row = VGroup(q, rope_q).arrange(RIGHT, buff=0.05)
        k_row = VGroup(k, rope_k).arrange(RIGHT, buff=0.05)
        k_row.next_to(q_row, DOWN, buff=0.1, aligned_edge=LEFT)
        v.next_to(k_row, DOWN, buff=0.1, aligned_edge=LEFT)
        qkv = VGroup(q_row, k_row, v)
        # End QKV Pro
        qkv.next_to(rms, RIGHT, buff=0.18)
        rms_qkv_link = make_link(rms, qkv, stroke_width=4)

        attn = make_detail_box("Attention", 1.1, 1.02, ORANGE, GOLD_A, 18)
        attn.next_to(qkv, RIGHT, buff=0.18, aligned_edge=UP)

        out_proj = make_detail_box("Out Proj", 1.0, 1.02, TEAL_E, TEAL_A, 16)
        out_proj.next_to(attn, RIGHT, buff=0.18)
        self.out_proj_block = out_proj

        plus = make_detail_box("+", 0.24, 0.24, BLUE_E, BLUE_A, 18)
        plus.next_to(out_proj, RIGHT, buff=0.12)

        # Create links between blocks
        c1 = make_link(rms, qkv, stroke_width=4)
        c2 = make_link(qkv, attn, stroke_width=4)
        c3 = make_link(attn, out_proj, stroke_width=4)
        c4 = make_link(out_proj, plus, stroke_width=4)
        q_link = Line(q.get_right(), rope_q.get_left(), color=WHITE, stroke_width=3)
        k_link = Line(k.get_right(), rope_k.get_left(), color=WHITE, stroke_width=3)
        frame = SurroundingRectangle(VGroup(rms, qkv, attn, out_proj, plus), color=GREEN, buff=0.12, stroke_width=2)

        u_conn = make_reverse_u_connector(rms, out_proj, stroke_width=4)

        self.add(frame, c1, c2, c3, c4, q_link, k_link, rms, qkv, attn, out_proj, plus, u_conn)


class TransformerTypeTwo(VGroup):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        rms = make_detail_box("RMS Norm", 0.55, 1.28, YELLOW_E, YELLOW_A, 16, rotate_label=True)
        self.rms_block = rms

        gate = make_detail_box("Gate", 1.0, 0.34, TEAL_E, TEAL_A, 18)
        up_proj = make_detail_box("Up Proj", 1.0, 0.34, TEAL_E, TEAL_A, 15)
        gate_up = VGroup(gate, up_proj).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        gate_up.next_to(rms, RIGHT, buff=0.18)

        swiglu = make_detail_box("SwiGLU", 0.42, 1.02, BLUE_E, BLUE_A, 16, rotate_label=True)
        swiglu.next_to(gate_up, RIGHT, buff=0.16).align_to(gate, UP)

        down_proj = make_detail_box("Down Proj", 1.05, 1.02, TEAL_E, TEAL_A, 16)
        self.down_proj_block = down_proj
        down_proj.next_to(swiglu, RIGHT, buff=0.18)

        plus = make_detail_box("+", 0.24, 0.24, BLUE_E, BLUE_A, 18)
        plus.next_to(down_proj, RIGHT, buff=0.12)

        c1 = make_link(rms, gate_up, stroke_width=4)
        c2 = make_link(gate_up, swiglu, stroke_width=4)
        c3 = make_link(swiglu, down_proj, stroke_width=4)
        c4 = make_link(down_proj, plus, stroke_width=4)
        gate_link = Line(gate.get_bottom(), up_proj.get_top(), color=WHITE, stroke_width=3)
        frame = SurroundingRectangle(VGroup(rms, gate_up, swiglu, down_proj, plus), color=GREEN, buff=0.12, stroke_width=2)

        u_conn = make_reverse_u_connector(rms, down_proj, stroke_width=4)

        self.add(frame, c1, c2, c3, c4, gate_link, rms, gate_up, swiglu, down_proj, plus, u_conn)

class CPU(VGroup):
    def __init__(
        self,
        color=BLUE,
        label_color=BLUE,
        body_size=2.2,
        pin_size=0.16,
        pin_gap=0.06,
        label_font_size=34,
        **kwargs,
    ):
        super().__init__(**kwargs)

        label = Text("CPU", font_size=label_font_size, color=label_color)

        body = RoundedRectangle(
            width=body_size,
            height=body_size,
            corner_radius=0.12,
            stroke_color=color,
            stroke_width=4,
            fill_color=color,
            fill_opacity=0.08,
        )

        die = RoundedRectangle(
            width=body_size * 0.58,
            height=body_size * 0.58,
            corner_radius=0.08,
            stroke_width=0,
            fill_color=color,
            fill_opacity=1,
        )

        pin_offsets = [-0.55, 0.0, 0.55]
        pins = VGroup()
        half = body_size / 2
        for offset in pin_offsets:
            pins.add(
                Rectangle(
                    width=pin_size,
                    height=pin_size * 0.55,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([offset, half + pin_size * 0.35 + pin_gap, 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size,
                    height=pin_size * 0.55,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([offset, -(half + pin_size * 0.35 + pin_gap), 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size * 0.55,
                    height=pin_size,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([half + pin_size * 0.35 + pin_gap, offset, 0])
            )
            pins.add(
                Rectangle(
                    width=pin_size * 0.55,
                    height=pin_size,
                    stroke_width=0,
                    fill_color=color,
                    fill_opacity=1,
                ).move_to([-(half + pin_size * 0.35 + pin_gap), offset, 0])
            )

        icon = VGroup(body, die, pins)
        self.add(label, icon)
        self.arrange(DOWN, buff=0.22)

class GPUFrame(VGroup):
    def __init__(self, label, width=14.0, height=0.95, **kwargs):
        super().__init__(**kwargs)
        self.frame = RoundedRectangle(
            width=width,
            height=height,
            corner_radius=0.03,
            stroke_color=GREY_B,
            stroke_width=2,
            fill_color=BLACK,
            fill_opacity=0.35,
        )
        self.label = Text(label, font_size=20, color=GREEN).rotate(PI / 2).next_to(self.frame, LEFT, buff=0.35)
        self.add(self.frame, self.label)


class VideoIntro(MovingCameraScene):
    def construct(self):
        # Title
        title = Text("Tensor Parallelism", font_size=42, color=YELLOW).to_edge(UP)

        # CPU Frame
        cpu0 = CPU().next_to(title, DOWN, buff=0.35).scale(0.8)
        self.play(Create(cpu0, run_time=0.1))


        # GPU Frame
        gpu0 = GPUFrame("GPU0").next_to(cpu0, DOWN, buff=0.35).scale(0.9)
        gpu1 = GPUFrame("GPU1").next_to(gpu0, DOWN, buff=0.35).scale(0.9)
        self.play(Create(gpu0), Create(gpu1), run_time=0.1)


        other_block = OtherBlock(label="Embedding", width=1.0, font_size=12).scale(1.0)
        transformer_blocks = VGroup(*[TransformerBlock().scale(1.0) for _ in range(4)])
        trailing_blocks = VGroup(
            OtherBlock(label="RMS Norm", width=1.15, font_size=11),
            OtherBlock(label="Linear", width=0.95, font_size=12),
            OtherBlock(label="Softmax", width=1.0, font_size=11),
        ).scale(1.0)

        top_row = VGroup(other_block, *transformer_blocks, *trailing_blocks).arrange(RIGHT, buff=0.1)
        top_row.move_to(gpu0.frame.get_center())
        top_row.shift(RIGHT * 0.35)
        self.play(Write(title), run_time=0.1)
        self.play(LaggedStart(*[FadeIn(block, shift=UP * 0.15) for block in top_row], lag_ratio=0.12), run_time=0.1)

        bottom_row = top_row.copy().arrange(RIGHT, buff=0.1)
        bottom_row.move_to(gpu1.frame.get_center())
        bottom_row.shift(RIGHT * 0.35)

        # Duplicate blocks on GPU 2
        self.play(
            LaggedStart(*[TransformFromCopy(src, dst) for src, dst in zip(top_row, bottom_row)], lag_ratio=0.12),
            run_time=0.1,
        )

        # Exapand transformer blocks to show details
        top_expanded_transformers = VGroup(
            TransformerTypeOne(),
            TransformerTypeTwo(),
            TransformerTypeOne(),
            TransformerTypeTwo(),
        ).scale(0.45)
        bottom_expanded_transformers = VGroup(
            TransformerTypeOne(),
            TransformerTypeTwo(),
            TransformerTypeOne(),
            TransformerTypeTwo(),
        ).scale(0.45)

        for target, source in zip(top_expanded_transformers, top_row[1:5]):
            target.move_to(source)
        for target, source in zip(bottom_expanded_transformers, bottom_row[1:5]):
            target.move_to(source)

        self.play(
            LaggedStart(
                *[ReplacementTransform(source, target) for source, target in zip(top_row[1:5], top_expanded_transformers)],
                *[ReplacementTransform(source, target) for source, target in zip(bottom_row[1:5], bottom_expanded_transformers)],
                lag_ratio=0.12,
            ),
            run_time=0.1,
        )

        # Save camera state before zooming
        self.camera.frame.save_state()

        # Move camera to focus on the first GPU
        self.play(
            self.camera.frame.animate.move_to(gpu0.get_center()).shift(LEFT * 3).shift(DOWN * 0.5).set_width(gpu0.get_width() * 0.5),
            run_time=1
        )

        self.wait(1)    

        # Helper function for data flow animation with camera pan
        def animate_data_flow_with_pan(source_mobject, target_mobject, color, label_text):
            data_chunk_new = RoundedRectangle(
                width=0.24,
                height=0.24,
                corner_radius=0.04,
                stroke_width=0,
                fill_color=color,
                fill_opacity=1,
            ).move_to(source_mobject.get_center())

            data_label = Text(label_text, font_size=16, color=WHITE).next_to(data_chunk_new, UP, buff=0.1)

            self.play(FadeIn(data_chunk_new, scale=1.2), FadeIn(data_label), run_time=0.4)
            self.play(Indicate(source_mobject, scale_factor=1.05, color=YELLOW), run_time=0.4)

            # Calculate the camera shift needed to follow the data chunk's horizontal movement
            camera_shift_x = target_mobject.get_center()[0] - source_mobject.get_center()[0]

            self.play(
                data_chunk_new.animate.move_to(target_mobject.get_center()),
                data_label.animate.next_to(target_mobject, UP, buff=0.1),
                self.camera.frame.animate.shift(RIGHT * camera_shift_x), # Pan camera
                run_time=0.4
            )
            self.play(Indicate(target_mobject, scale_factor=1.05, color=YELLOW), run_time=0.4)
            self.wait(0.5)
            self.play(FadeOut(data_chunk_new, scale=0.8), FadeOut(data_label), run_time=0.4)

        # Animate data flow from GPU0 embedding to GPU1 embedding
        animate_data_flow_with_pan(top_row[0], bottom_row[0], RED, "Embedding")

        SHIFT_ITEMS = [LEFT * 4.5, LEFT * 3.1, LEFT * 0.7, RIGHT * 1.3, RIGHT * 3.6, RIGHT * 5.5]
        # Some hardcode numbers hihi
        for _ in range(6):
            if _ == 1:
                # Zoom camera in
                self.play(
                    self.camera.frame.animate.move_to(gpu0.get_center()).shift(LEFT * 3).shift(DOWN * 0.5).set_width(gpu0.get_width() * 0.2),
                    run_time=1
                )


                matrix_center = [top_expanded_transformers[0].get_center()[0], (gpu0.get_bottom()[1] + gpu1.get_top()[1]) / 2, 0]
                matrix1 = ImageMobject("./assets/1_1.png").set_height(0.35)
                matrix1.move_to(matrix_center)
                self.play(FadeIn(matrix1))
                self.wait(6)

                matrix2 = ImageMobject("./assets/1_2.png").set_height(0.35)
                matrix2.move_to(matrix_center)
                self.play(FadeOut(matrix1), FadeIn(matrix2))
                self.wait(6)


                matrix_2_1 = ImageMobject("./assets/2_1.png").set_height(0.35)
                matrix_2_1.move_to(matrix_center)
                self.play(FadeOut(matrix2), FadeIn(matrix_2_1))
                self.wait(6)
                
                matrix_2_2 = ImageMobject("./assets/2_2.png").set_height(0.35)
                matrix_2_2.move_to(matrix_center)
                self.play(FadeOut(matrix_2_1), FadeIn(matrix_2_2))
                self.wait(3)

                matrix_2_3 = ImageMobject("./assets/2_3.png").set_height(0.35)
                matrix_2_3.move_to(matrix_center)
                self.play(FadeOut(matrix_2_2), FadeIn(matrix_2_3))
                self.wait(3)

                matrix_2_4 = ImageMobject("./assets/2_4.png").set_height(0.35)
                matrix_2_4.move_to(matrix_center)
                self.play(FadeOut(matrix_2_3), FadeIn(matrix_2_4))
                self.wait(4)

                matrix_2_5 = ImageMobject("./assets/2_5.png").set_height(0.35)
                matrix_2_5.move_to(matrix_center)
                self.play(FadeOut(matrix_2_4), FadeIn(matrix_2_5))
                self.wait(2)

                self.play(FadeOut(matrix_2_5))
                self.wait(6)

                # Zoom camera out
                self.play(
                    self.camera.frame.animate.move_to(gpu0.get_center()).shift(LEFT * 3).shift(DOWN * 0.5).set_width(gpu0.get_width() * 0.5),
                    run_time=1
                )

            if (_ > 0 and _ < 5):
                if _ % 2 == 1:
                    # 1. RMS from GPU0 to GPU1 (using the first TransformerTypeOne)
                    animate_data_flow_with_pan(top_expanded_transformers[_-1].rms_block, bottom_expanded_transformers[_-1].rms_block, YELLOW, "RMS")

                    # 2. Out Proj from GPU0 to GPU1 (using the first TransformerTypeOne)
                    animate_data_flow_with_pan(top_expanded_transformers[_-1].out_proj_block, bottom_expanded_transformers[_-1].out_proj_block, TEAL_E, "Out Proj")
                else:
                    # 1. RMS from GPU0 to GPU1 (using the first TransformerTypeOne)
                    animate_data_flow_with_pan(top_expanded_transformers[_-1].rms_block, bottom_expanded_transformers[_-1].rms_block, YELLOW, "RMS")

                    # 3. Down Proj from GPU0 to GPU1 (using the first TransformerTypeTwo)
                    animate_data_flow_with_pan(top_expanded_transformers[_-1].down_proj_block, bottom_expanded_transformers[_-1].down_proj_block, TEAL_E, "Down Proj")

            # 1.Create a middle block call "All Reduce Sum" connect 2 GPUs ath embedding layer
            all_reduce = OtherBlock(label="All Reduce\nSum", width=1.5,
                                font_size=14).next_to(gpu0, DOWN, buff=-0.2).shift(SHIFT_ITEMS[_]).scale(0.25)
            # Get the x-coordinate of the all_reduce block for vertical alignment
            all_reduce_x = all_reduce.get_center()[0]
            # Create start/end points for vertical lines by adjusting x-coordinates
            gpu0_bottom_aligned = gpu0.get_bottom().copy()
            gpu0_bottom_aligned[0] = all_reduce_x
            gpu1_top_aligned = gpu1.get_top().copy()
            gpu1_top_aligned[0] = all_reduce_x

            line_gpu0_to_all_reduce = Line(gpu0_bottom_aligned, all_reduce.get_top(), color=YELLOW, stroke_width=3)
            line_all_reduce_to_gpu1 = Line(all_reduce.get_bottom(), gpu1_top_aligned, color=YELLOW, stroke_width=3)

            self.play(
                FadeIn(all_reduce),
                Create(line_gpu0_to_all_reduce),
                Create(line_all_reduce_to_gpu1),
                run_time=0.4
            )

            if _ < 4:
                # Move camera to focus to the right
                self.play(
                    self.camera.frame.animate.shift(RIGHT * 1.5),
                    run_time=1
                )


        self.wait(2);
        # Restore camera to see both GPUs
        self.play(Restore(self.camera.frame), run_time=1)

        self.wait(5)
