"""Typeset the complete Markdown paper; code blocks carry exact ASCII equations."""
from pathlib import Path
import re, html
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, Table, TableStyle, Image, KeepTogether, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
ROOT=Path(__file__).resolve().parents[1]

def main():
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='AuditBody',fontName='Times-Roman',fontSize=10.5,leading=14,spaceAfter=7))
    styles.add(ParagraphStyle(name='AuditCode',fontName='Courier',fontSize=8.4,leading=11,spaceAfter=10,backColor=colors.HexColor('#f0f4f6'),borderPadding=7))
    styles['Title'].fontName='Times-Bold';styles['Title'].fontSize=25;styles['Title'].leading=29
    styles['Heading1'].fontName='Times-Bold';styles['Heading1'].textColor=colors.HexColor('#16384c')
    story=[]; lines=(ROOT/'WHITE_PAPER.md').read_text(encoding='utf-8').splitlines(); i=0
    def para(s,style='AuditBody'):
        s=html.escape(s).replace('`','')
        s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
        return Paragraph(s,styles[style])
    while i<len(lines):
        line=lines[i]
        if line.startswith('```'):
            block=[];i+=1
            while i<len(lines) and not lines[i].startswith('```'):block.append(lines[i]);i+=1
            story.append(Preformatted('\n'.join(block),styles['AuditCode']))
        elif line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                cells=[x.strip() for x in lines[i].strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+',x) for x in cells):rows.append([para(x) for x in cells])
                i+=1
            table=Table(rows,colWidths=[50,102,90,119,119],repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4edf2')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#aebbc4')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5)]))
            story.append(table);story.append(Spacer(1,10));continue
        elif line.startswith('# '):story.append(para(line[2:],'Title'));story.append(Spacer(1,12))
        elif line.startswith('## '):story.append(para(line[3:],'Heading1'))
        elif line.startswith('### '):story.append(para(line[4:],'Heading2'))
        elif re.match(r'^\d+\. ',line):
            story.append(para(line));
        elif line.strip():
            body=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','```','|')) and not re.match(r'^\d+\. ',lines[i]):body.append(lines[i]);i+=1
            story.append(para(' '.join(body)));continue
        i+=1
    story.append(Spacer(1,18));story.append(para('Diagnostic figures','Heading1'))
    story.append(Image(str(ROOT/'figures/diagnostics.png'),width=480,height=140))
    story.append(para('Independent toy recurrences. These figures do not report Titans benchmark performance.'))
    story.append(Image(str(ROOT/'figures/stability_boundary.png'),width=390,height=260))
    story.append(PageBreak())
    story.append(para('Constructive chunk stability','Heading1'))
    story.append(Image(str(ROOT/'figures/chunk_stability.png'),width=480,height=175))
    story.append(para('Exact scalar step thresholds and synthetic chunk-end trajectories. The safeguard changes effective step q; no model training is represented.'))
    story.append(Image(str(ROOT/'figures/momentum_certificate.png'),width=480,height=175))
    story.append(para('Numerical radius sweep and a trajectory in the exact certified family. The continuum guarantee follows from rational endpoint checks and matrix convexity, not from the sweep.'))
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#aebbc4'));canvas.line(54,43,558,43)
        canvas.setFont('Helvetica',8);canvas.drawString(54,31,'J. P. Jackson | Independent Titans Audit | v1.1.0');canvas.drawRightString(558,31,str(doc.page))
    doc=SimpleDocTemplate(str(ROOT/'WHITE_PAPER.pdf'),pagesize=(612,792),rightMargin=54,leftMargin=54,topMargin=48,bottomMargin=57,title="Independent Mathematical Audit of Google's Titans",author='James Paul Jackson')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(ROOT/'WHITE_PAPER.pdf')

if __name__=='__main__':main()
