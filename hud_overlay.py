import multiprocessing
import queue

def _hud_worker(state_queue):
    import os
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
    import pygame
    import win32api
    import win32con
    import win32gui
    
    pygame.init()
    
    # Get screen dimensions
    info = pygame.display.Info()
    w, h = info.current_w, info.current_h
    
    # Create a borderless window overlaying the entire screen
    screen = pygame.display.set_mode((w, h), pygame.NOFRAME | pygame.SRCALPHA)
    
    # Get window handle
    hwnd = pygame.display.get_wm_info()["window"]
    
    # Set window to be layered and transparent (click-through)
    win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE,
                           win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE) | 
                           win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_TOPMOST)
                           
    # Set colorkey to absolute black (0,0,0) to make it invisible
    win32gui.SetLayeredWindowAttributes(hwnd, win32api.RGB(0, 0, 0), 0, win32con.LWA_COLORKEY)
    
    # Fonts
    font_large = pygame.font.SysFont("segoeui", 48, bold=True)
    font_small = pygame.font.SysFont("segoeui", 24)
    
    state_text = "INITIALIZING..."
    user_text = ""
    agent_text = ""
    
    clock = pygame.time.Clock()
    running = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        try:
            msg = state_queue.get_nowait()
            if msg["type"] == "STATE":
                state_text = msg["content"]
            elif msg["type"] == "USER":
                user_text = msg["content"]
            elif msg["type"] == "AGENT":
                agent_text = msg["content"]
            elif msg["type"] == "STOP":
                running = False
        except queue.Empty:
            pass
            
        # Transparent background
        screen.fill((0, 0, 0)) 
        
        # HUD Panel Dimensions
        margin = 50
        
        # Draw State
        color = (0, 255, 255)
        if "CONFUSED" in state_text: color = (255, 165, 0)
        if "ERROR" in state_text or "INTERRUPTED" in state_text: color = (255, 50, 50)
        
        state_surf = font_large.render(f"[{state_text}]", True, color)
        screen.blit(state_surf, (w - state_surf.get_width() - margin, margin))
        
        # Draw User Text
        if user_text:
            u_surf = font_small.render(f"YOU: {user_text}", True, (200, 200, 200))
            screen.blit(u_surf, (w - u_surf.get_width() - margin, margin + 60))
            
        # Draw Agent Text
        if agent_text:
            a_surf = font_small.render(f"JARVIS: {agent_text}", True, (50, 255, 50))
            screen.blit(a_surf, (w - a_surf.get_width() - margin, margin + 100))
            
        pygame.display.flip()
        clock.tick(30)
        
    pygame.quit()

class HologramHUD:
    def __init__(self):
        self.queue = multiprocessing.Queue()
        self.process = multiprocessing.Process(target=_hud_worker, args=(self.queue,))
        self.process.start()
        
    def set_state(self, state: str):
        self.queue.put({"type": "STATE", "content": state})
        
    def set_user_text(self, text: str):
        self.queue.put({"type": "USER", "content": text})
        
    def set_agent_text(self, text: str):
        # We only display the last 100 characters to prevent HUD overflow
        text = text[-100:] if len(text) > 100 else text
        self.queue.put({"type": "AGENT", "content": text})
        
    def stop(self):
        self.queue.put({"type": "STOP"})
        self.process.join()
