package va.vt.cbil;

import ij.ImagePlus;
import ij.ImageStack;
import ij.io.FileSaver;
import java.io.*;

/**
 * Noninteractive driver for the released AQuA-Fiji 1.1.3 plugin.
 * Place in the plugin's Java package to call its six detection workers directly.
 * No GUI is opened and no Fiji installation files are changed.
 */
public final class EbAqua {
    static int count(int[][][] labels) {
        int n=0;
        for(int[][] col:labels) for(int[] v:col) for(int id:v) if(id>n)n=id;
        return n;
    }
    static void run(String[] args) throws Exception {
        final int size=args.length>5?Integer.parseInt(args[5]):112, t=Integer.parseInt(args[0]);
        final double rx=Double.parseDouble(args[1]), ry=Double.parseDouble(args[2]);
        final float dt=Float.parseFloat(args[3]);
        File dir=new File(args[4]);
        String base=dir.getCanonicalPath()+File.separator;
        ImageStack stack=new ImageStack(size,size);
        try(DataInputStream din=new DataInputStream(new BufferedInputStream(new FileInputStream(base+"input.bin")))) {
            for(int j=0;j<t;j++){
                short[] a=new short[size*size];
                for(int i=0;i<a.length;i++)a[i]=din.readShort();
                stack.addSlice(null,a);
            }
            if(din.read()!=-1)throw new IOException("unexpected input length");
        }
        String tif=base+"movie.tif";
        if(!new FileSaver(new ImagePlus("plane",stack)).saveAsTiffStack(tif))throw new IOException(tif);
        ImageDealer d=new ImageDealer(tif,base,0,1);
        if(d.pages!=t || d.width!=size || d.height!=size)throw new IOException("stack dimensions");
        d.center=new CenterGroupPanel(d);
        d.opts.frameRate=dt;
        d.opts.spatialRes=1f; // pixel coordinates only
        d.setSignalProcessingParameters(7f,0.2f,4);
        if(t<25){d.opts.movAvgWin=5; d.opts.cut=t;}
        byte[] roi=args.length>5?java.nio.file.Files.readAllBytes(new File(base+"mask.bin").toPath()):null;
        if(roi!=null && roi.length!=size*size)throw new IOException("mask dimensions");
        d.nameLst.put(1,roi==null?"EB":"Odor ROIs");
        for(int x=0;x<size;x++)for(int y=0;y<size;y++){
            double r=Math.hypot((x-size/2)/rx,(y-size/2)/ry);
            boolean on=roi!=null ? roi[y*size+x]!=0 : r>=0.55 && r<=1.30;
            d.regionMark[x][y]=on;d.regionMarkLabel[x][y]=on?1:0;
        }
        int[][][] labels=new ProgressBarRealizedStep1(d).doInBackground();
        int active=count(labels),sv=0,evt=0,clean=0;
        System.out.println("active: "+active);
        if(active>0){
            labels=new ProgressBarRealizedStep2(d).doInBackground();
            sv=count(labels);
            System.out.println("supervoxels: "+sv);
        }
        if(sv>0){
            labels=new ProgressBarRealizedStep3(d).doInBackground();
            evt=count(labels);
            System.out.println("events: "+evt);
        }
        if(evt>0){
            labels=new ProgressBarRealizedStep4(d).doInBackground();
            clean=count(labels);
            System.out.println("clean: "+clean);
        }
        if(clean>0){
            labels=new ProgressBarRealizedStep5(d).doInBackground();
            labels=new ProgressBarRealizedStep6(d).doInBackground();
        }
        int n=count(labels);
        try(DataOutputStream o=new DataOutputStream(new BufferedOutputStream(new FileOutputStream(base+"points.bin")))){
            for(int j=0;j<t;j++) for(int y=0;y<size;y++)for(int x=0;x<size;x++){
                if(labels[x][y][j]>0 && d.regionMark[x][y]){
                    o.writeInt(j);o.writeInt(y);o.writeInt(x);o.writeInt(labels[x][y][j]);o.writeFloat(d.dF[x][y][j]);
                }
            }
        }
        try(PrintWriter out=new PrintWriter(base+"stages.csv")){
            out.println("active_regions,supervoxels,candidate_events,cleaned,final_events,noise_variance");
            out.println(active+","+sv+","+evt+","+clean+","+n+","+d.opts.varEst);
        }
        System.out.println("finished "+n);
    }
    public static void main(String[] args) {
        try {run(args);System.exit(0);}catch(Throwable e){e.printStackTrace();System.exit(1);}
    }
}
