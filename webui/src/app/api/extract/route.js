import { spawn } from 'child_process';
import { NextResponse } from 'next/server';

export async function POST(req) {
    try {
        const body = await req.json();
        const { url, liteMode } = body;

        if (!url) {
            return NextResponse.json({ error: "URL is required" }, { status: 400 });
        }

        const encoder = new TextEncoder();
        
        const stream = new ReadableStream({
            start(controller) {
                const args = ['run', 'python', '-m', 'youtube_slide_extractor.extract_slides', url];
                if (liteMode) args.push('--lite');
                
                const process = spawn('uv', args, { cwd: '../' });
                
                process.stdout.on('data', (data) => {
                    controller.enqueue(encoder.encode(data.toString()));
                });
                
                process.stderr.on('data', (data) => {
                    controller.enqueue(encoder.encode(data.toString()));
                });
                
                process.on('close', (code) => {
                    controller.enqueue(encoder.encode(`\n[Process completed with code ${code}]`));
                    controller.close();
                });
                
                process.on('error', (err) => {
                    controller.enqueue(encoder.encode(`\n[Error: ${err.message}]`));
                    controller.close();
                });
            }
        });

        return new Response(stream, {
            headers: {
                'Content-Type': 'text/event-stream',
                'Cache-Control': 'no-cache',
                'Connection': 'keep-alive',
            },
        });

    } catch (e) {
        return NextResponse.json({ error: e.message }, { status: 500 });
    }
}
