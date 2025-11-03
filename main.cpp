// main.cpp (исправленный)
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <vector>
#include <iostream>
#include <cmath>
using namespace std;
using glm::vec2; using glm::vec3; using glm::mat4;

int W=1000,H=700;
float yaw=45.0f,pitch=-20.0f,dist=6.0f;
double lastX=0.0,lastY=0.0; bool drag=false;
bool lighting=true,aa=true; int mode=1;
GLuint shaderProg=0,vao=0,vbo=0,ebo=0;
GLuint colorProg = 0;
GLuint pointsVao=0,pointsVbo=0,textureID=0;
int tess=12,selectedCP=0; bool showControlPoints=true,showAxes=true;

const char* vs_src=R"(
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNorm;
layout(location=2) in vec2 aTex;
out vec3 FragPos;
out vec3 Normal;
out vec2 TexCoord;
uniform mat4 MVP;
uniform vec3 color;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main(){
    FragPos=vec3(model*vec4(aPos,1.0));
    Normal=mat3(transpose(inverse(model)))*aNorm;
    TexCoord=aTex;
    gl_Position=projection*view*vec4(FragPos,1.0);
}
)";

const char* fs_src=R"(
#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;
out vec4 FragColor;
uniform sampler2D tex;
uniform vec3 lightPos;
uniform vec3 viewPos;
uniform bool lighting;
uniform int mode;
float hash(float n){return fract(sin(n)*43758.5453123);}
float noise(vec3 x){
    vec3 p=floor(x); vec3 f=fract(x); f=f*f*(3.0-2.0*f);
    float n=p.x+p.y*57.0+113.0*p.z;
    float r=mix(mix(mix(hash(n+0.0),hash(n+1.0),f.x),
                     mix(hash(n+57.0),hash(n+58.0),f.x),f.y),
                 mix(mix(hash(n+113.0),hash(n+114.0),f.x),
                     mix(hash(n+170.0),hash(n+171.0),f.x),f.y),f.z);
    return r;
}
float fbm(vec3 x){float v=0.0,a=0.5;for(int i=0;i<5;i++){v+=a*noise(x);x*=2.0;a*=0.5;}return v;}
vec3 proceduralColor(vec3 p){
    float m=fbm(p*1.5);
    float marble=sin(p.x*5.0+m*6.0);
    vec3 base1=vec3(0.95,0.94,0.9);
    vec3 base2=vec3(0.4,0.35,0.33);
    float t=0.5+0.5*marble;
    return mix(base1,base2,smoothstep(0.0,1.0,t));
}
void main(){
    vec3 norm=normalize(Normal);
    vec3 color;
    if(mode==1) color=texture(tex,TexCoord).rgb;
    else color=proceduralColor(FragPos);
    vec3 lightDir=normalize(lightPos-FragPos);
    float diff=max(dot(norm,lightDir),0.0);
    vec3 viewDir=normalize(viewPos-FragPos);
    vec3 reflectDir=reflect(-lightDir,norm);
    float spec=pow(max(dot(viewDir,reflectDir),0.0),32.0);
    vec3 ambient=0.2*color;
    vec3 diffuse=diff*color;
    vec3 specular=vec3(1.0)*spec;
    vec3 res=lighting?(ambient+0.6*diffuse+0.4*specular):color;
    FragColor=vec4(res,1.0);
}
)";
const char* color_vs = R"(
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 MVP;
void main(){
    gl_Position = MVP * vec4(aPos, 1.0);
}
)";

const char* color_fs = R"(
#version 330 core
out vec4 FragColor;
uniform vec3 color;
void main(){
    FragColor = vec4(color, 1.0);
}
)";


GLuint compileShader(GLenum t,const char*src){
    GLuint s=glCreateShader(t);
    glShaderSource(s,1,&src,nullptr);
    glCompileShader(s);
    GLint ok; glGetShaderiv(s,GL_COMPILE_STATUS,&ok);
    if(!ok){char buf[2048];glGetShaderInfoLog(s,2048,nullptr,buf);cerr<<"Shader error:\n"<<buf<<"\n";}
    return s;
}
GLuint linkProgram(const char*vs,const char*fs){
    GLuint vsid=compileShader(GL_VERTEX_SHADER,vs);
    GLuint fsid=compileShader(GL_FRAGMENT_SHADER,fs);
    GLuint p=glCreateProgram();
    glAttachShader(p,vsid); glAttachShader(p,fsid); glLinkProgram(p);
    GLint ok; glGetProgramiv(p,GL_LINK_STATUS,&ok);
    if(!ok){char buf[2048];glGetProgramInfoLog(p,2048,nullptr,buf);cerr<<"Link error:\n"<<buf<<"\n";}
    glDeleteShader(vsid); glDeleteShader(fsid);
    return p;
}
void loadTexture(const char*path){
    stbi_set_flip_vertically_on_load(true);
    glGenTextures(1,&textureID);
    glBindTexture(GL_TEXTURE_2D,textureID);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
    int w,h,n; unsigned char*data=stbi_load(path,&w,&h,&n,0);
    if(data){
        GLenum fmt = (n==3)?GL_RGB:GL_RGBA;
        glTexImage2D(GL_TEXTURE_2D,0,fmt,w,h,0,fmt,GL_UNSIGNED_BYTE,data);
        glGenerateMipmap(GL_TEXTURE_2D);
        cerr<<"Loaded texture "<<path<<" ("<<w<<"x"<<h<<", "<<n<<" channels)\n";
    } else cerr<<"Failed load texture: "<<path<<"\n";
    stbi_image_free(data);
}

struct Vertex{vec3 p;vec3 n;vec2 uv;};
vec3 cp[16];
void initControlPoints(){
    cp[0]=vec3(-1.5f,-1.0f,1.5f);
    cp[1]=vec3(-0.5f,-0.5f,1.0f);
    cp[2]=vec3(0.5f,-0.5f,1.0f);
    cp[3]=vec3(1.5f,-1.0f,1.5f);
    cp[4]=vec3(-1.5f,-0.5f,0.5f);
    cp[5]=vec3(-0.5f,0.2f,0.2f);
    cp[6]=vec3(0.5f,0.1f,0.3f);
    cp[7]=vec3(1.5f,-0.5f,0.5f);
    cp[8]=vec3(-1.5f,0.5f,-0.5f);
    cp[9]=vec3(-0.5f,0.9f,-0.2f);
    cp[10]=vec3(0.5f,0.9f,-0.2f);
    cp[11]=vec3(1.5f,0.5f,-0.5f);
    cp[12]=vec3(-1.5f,1.0f,-1.5f);
    cp[13]=vec3(-0.5f,0.7f,-1.0f);
    cp[14]=vec3(0.5f,0.7f,-1.0f);
    cp[15]=vec3(1.5f,1.0f,-1.5f);
}
vec3 bezierPos(float u,float v){
    vec3 p(0.0f);
    float Bu[4],Bv[4];
    Bu[0]=(1-u)*(1-u)*(1-u);
    Bu[1]=3*u*(1-u)*(1-u);
    Bu[2]=3*u*u*(1-u);
    Bu[3]=u*u*u;
    Bv[0]=(1-v)*(1-v)*(1-v);
    Bv[1]=3*v*(1-v)*(1-v);
    Bv[2]=3*v*v*(1-v);
    Bv[3]=v*v*v;
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) p += cp[i*4+j] * Bu[j] * Bv[i];
    return p;
}
vec3 bezierDu(float u,float v){
    vec3 p(0.0f);
    float dBu[4],Bv[4];
    dBu[0]=-3*(1-u)*(1-u);
    dBu[1]=3*(1-u)*(1-u)-6*u*(1-u);
    dBu[2]=6*u*(1-u)-3*u*u;
    dBu[3]=3*u*u;
    Bv[0]=(1-v)*(1-v)*(1-v);
    Bv[1]=3*v*(1-v)*(1-v);
    Bv[2]=3*v*v*(1-v);
    Bv[3]=v*v*v;
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) p += cp[i*4+j] * dBu[j] * Bv[i];
    return p;
}
vec3 bezierDv(float u,float v){
    vec3 p(0.0f);
    float Bu[4],dBv[4];
    Bu[0]=(1-u)*(1-u)*(1-u);
    Bu[1]=3*u*(1-u)*(1-u);
    Bu[2]=3*u*u*(1-u);
    Bu[3]=u*u*u;
    dBv[0]=-3*(1-v)*(1-v);
    dBv[1]=3*(1-v)*(1-v)-6*v*(1-v);
    dBv[2]=6*v*(1-v)-3*v*v;
    dBv[3]=3*v*v;
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) p += cp[i*4+j] * Bu[j] * dBv[i];
    return p;
}

vector<Vertex> vertices; vector<unsigned int> indices;
void buildPatch(int T){
    vertices.clear(); indices.clear();
    int N=T;
    for(int i=0;i<=N;i++){
        float v=float(i)/float(N);
        for(int j=0;j<=N;j++){
            float u=float(j)/float(N);
            vec3 pos=bezierPos(u,v);
            vec3 du=bezierDu(u,v);
            vec3 dv=bezierDv(u,v);
            vec3 n=glm::normalize(glm::cross(du,dv));
            Vertex vert{pos,n,vec2(u,v)};
            vertices.push_back(vert);
        }
    }
    for(int i=0;i<N;i++) for(int j=0;j<N;j++){
        unsigned int a=i*(N+1)+j,b=a+1,c=a+(N+1),d=c+1;
        indices.insert(indices.end(),{a,b,d,a,d,c});
    }
    if(vao==0) glGenVertexArrays(1,&vao);
    if(vbo==0) glGenBuffers(1,&vbo);
    if(ebo==0) glGenBuffers(1,&ebo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER,vbo);
    glBufferData(GL_ARRAY_BUFFER,vertices.size()*sizeof(Vertex),vertices.data(),GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,indices.size()*sizeof(unsigned int),indices.data(),GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),(void*)offsetof(Vertex,p));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(Vertex),(void*)offsetof(Vertex,n));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,sizeof(Vertex),(void*)offsetof(Vertex,uv));
    glBindVertexArray(0);
}
void rebuildPatch(){ buildPatch(tess); }

struct V{vec3 p;vec3 n;vec2 uv;};
vector<V> meshV; vector<unsigned int> meshI; GLuint meshVao=0,meshVbo=0,meshEbo=0;
void genSphere(int slices,int stacks){
    meshV.clear(); meshI.clear();
    for(int i=0;i<=stacks;i++){
        float v=float(i)/float(stacks); float phi=v*glm::pi<float>();
        for(int j=0;j<=slices;j++){
            float u=float(j)/float(slices); float theta=u*2.0f*glm::pi<float>();
            float x=sin(phi)*cos(theta),y=cos(phi),z=sin(phi)*sin(theta);
            meshV.push_back({vec3(x,y,z),glm::normalize(vec3(x,y,z)),vec2(u,v)});
        }
    }
    for(int i=0;i<stacks;i++) for(int j=0;j<slices;j++){
        unsigned int a=i*(slices+1)+j,b=a+1,c=a+(slices+1),d=c+1;
        meshI.insert(meshI.end(),{a,b,d,a,d,c});
    }
}
void buildMeshForMode2(){
    genSphere(40,40);
    if(meshVao==0) glGenVertexArrays(1,&meshVao);
    if(meshVbo==0) glGenBuffers(1,&meshVbo);
    if(meshEbo==0) glGenBuffers(1,&meshEbo);
    glBindVertexArray(meshVao);
    glBindBuffer(GL_ARRAY_BUFFER,meshVbo);
    glBufferData(GL_ARRAY_BUFFER,meshV.size()*sizeof(V),meshV.data(),GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,meshEbo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,meshI.size()*sizeof(unsigned int),meshI.data(),GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,sizeof(V),(void*)offsetof(V,p));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,sizeof(V),(void*)offsetof(V,n));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2,2,GL_FLOAT,GL_FALSE,sizeof(V),(void*)offsetof(V,uv));
    glBindVertexArray(0);
}

void cursorPosCallback(GLFWwindow*w,double x,double y){
    if(drag){
        yaw += float(x-lastX) * 0.3f;
        pitch -= float(y-lastY) * 0.3f;
        if(pitch>89) pitch=89;
        if(pitch<-89) pitch=-89;
        lastX = x; lastY = y;
    }
}
void mouseButtonCallback(GLFWwindow*w,int button,int action,int mods){
    if(button==GLFW_MOUSE_BUTTON_LEFT){
        if(action==GLFW_PRESS){ drag=true; glfwGetCursorPos(w,&lastX,&lastY); }
        else drag=false;
    }
}
void framebufferCallback(GLFWwindow*,int width,int height){ W=width; H=height; if(H==0) H=1; glViewport(0,0,W,H); }
void keyCallback(GLFWwindow*w,int key,int sc,int action,int mods){
    if(action!=GLFW_PRESS && action!=GLFW_REPEAT) return;
    if(key==GLFW_KEY_T){ aa=!aa; if(aa) glEnable(GL_MULTISAMPLE); else glDisable(GL_MULTISAMPLE); }
    if(key==GLFW_KEY_L) lighting=!lighting;
    if(key==GLFW_KEY_R){ yaw=45; pitch=-20; dist=6; }
    if(key==GLFW_KEY_1) mode=1;
    if(key==GLFW_KEY_2) mode=2;
    if(key==GLFW_KEY_KP_ADD || key==GLFW_KEY_EQUAL){ tess=min(64,tess+1); rebuildPatch(); }
    if(key==GLFW_KEY_KP_SUBTRACT || key==GLFW_KEY_MINUS){ tess=max(1,tess-1); rebuildPatch(); }
    if(key==GLFW_KEY_C) showControlPoints=!showControlPoints;
    if(key==GLFW_KEY_X) showAxes=!showAxes;
    // select control point by number keys 0..9 (0..9 -> 0..9)
    if(key>=GLFW_KEY_0 && key<=GLFW_KEY_9){ int v = key - GLFW_KEY_0; if(v<16) selectedCP = v; }
    // additional selects
    if(key==GLFW_KEY_U) selectedCP=10;
    if(key==GLFW_KEY_I) selectedCP=11;
    if(key==GLFW_KEY_O) selectedCP=12;
    if(key==GLFW_KEY_P) selectedCP=13;
    if(key==GLFW_KEY_LEFT_BRACKET) selectedCP=14;
    if(key==GLFW_KEY_RIGHT_BRACKET) selectedCP=15;
    float step = 0.05f;
    // movement keys for selected control point
    if(key==GLFW_KEY_W) cp[selectedCP].z += step;
    if(key==GLFW_KEY_S) cp[selectedCP].z -= step;
    if(key==GLFW_KEY_LEFT) cp[selectedCP].x -= step;
    if(key==GLFW_KEY_RIGHT) cp[selectedCP].x += step;
    if(key==GLFW_KEY_UP) cp[selectedCP].y += step;
    if(key==GLFW_KEY_DOWN) cp[selectedCP].y -= step;
    // camera zoom with +/- (numpad or regular)
    if(key==GLFW_KEY_PAGE_UP) dist = max(1.0f, dist - 0.5f);
    if(key==GLFW_KEY_PAGE_DOWN) dist += 0.5f;
    rebuildPatch();
}

int main(){
    if(!glfwInit()) return -1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR,3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR,3);
    glfwWindowHint(GLFW_SAMPLES,4);
    GLFWwindow*w = glfwCreateWindow(W,H,"Part3 - Bezier & Procedural",nullptr,nullptr);
    if(!w){ glfwTerminate(); return -1; }
    glfwMakeContextCurrent(w);
    if(!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)){ cerr<<"GLAD load fail\n"; return -1; }
    glfwSetFramebufferSizeCallback(w,framebufferCallback);
    glfwSetKeyCallback(w,keyCallback);
    glfwSetCursorPosCallback(w,cursorPosCallback);
    glfwSetMouseButtonCallback(w,mouseButtonCallback);
    glEnable(GL_DEPTH_TEST);
    if(aa) glEnable(GL_MULTISAMPLE);
    shaderProg = linkProgram(vs_src, fs_src);
    // create simple color program after GL context is available
    colorProg = linkProgram(color_vs, color_fs);

    // load texture: убедись, что brick.jpg лежит в рабочей папке (или измени путь)
    loadTexture("brick.jpg");
    glUseProgram(shaderProg);
    glUniform1i(glGetUniformLocation(shaderProg,"tex"), 0); // texture unit 0

    initControlPoints();
    rebuildPatch();
    buildMeshForMode2();

    // small VAO for drawing control points as GL_POINTS
    if(pointsVao==0) glGenVertexArrays(1,&pointsVao);
    if(pointsVbo==0) glGenBuffers(1,&pointsVbo);

    while(!glfwWindowShouldClose(w)){
        glClearColor(0.15f,0.17f,0.2f,1.0f);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);

        // camera position from yaw/pitch/dist (spherical -> cartesian)
        float yawRad = glm::radians(yaw), pitchRad = glm::radians(pitch);
        vec3 camPos = vec3(
            dist * cos(pitchRad) * cos(yawRad),
            dist * sin(pitchRad),
            dist * cos(pitchRad) * sin(yawRad)
        );
        mat4 model(1.0f);
        mat4 view = glm::lookAt(camPos, vec3(0,0,0), vec3(0,1,0));
        mat4 proj = glm::perspective(glm::radians(45.0f), float(W)/float(H), 0.1f, 100.0f);

        glUseProgram(shaderProg);
        glUniformMatrix4fv(glGetUniformLocation(shaderProg,"model"),1,GL_FALSE,glm::value_ptr(model));
        glUniformMatrix4fv(glGetUniformLocation(shaderProg,"view"),1,GL_FALSE,glm::value_ptr(view));
        glUniformMatrix4fv(glGetUniformLocation(shaderProg,"projection"),1,GL_FALSE,glm::value_ptr(proj));
        glUniform1i(glGetUniformLocation(shaderProg,"lighting"), lighting ? 1 : 0);
        glUniform1i(glGetUniformLocation(shaderProg,"mode"), mode);
        glUniform3f(glGetUniformLocation(shaderProg,"lightPos"), 4.0f, 4.0f, 4.0f);
        glUniform3f(glGetUniformLocation(shaderProg,"viewPos"), camPos.x, camPos.y, camPos.z);

        if(mode==1){
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textureID);
            glBindVertexArray(vao);
            glDrawElements(GL_TRIANGLES, (GLsizei)indices.size(), GL_UNSIGNED_INT, 0);
            glBindVertexArray(0);
        } else {
            glBindVertexArray(meshVao);
            glDrawElements(GL_TRIANGLES, (GLsizei)meshI.size(), GL_UNSIGNED_INT, 0);
            glBindVertexArray(0);
        }

        // === draw control points ===
        if(showControlPoints){
            glUseProgram(colorProg);
            mat4 mvp = proj * view * model;
            glUniformMatrix4fv(glGetUniformLocation(colorProg,"MVP"),1,GL_FALSE,glm::value_ptr(mvp));

            // точки управления (все серые)
            glBindVertexArray(pointsVao);
            glBindBuffer(GL_ARRAY_BUFFER, pointsVbo);
            glBufferData(GL_ARRAY_BUFFER, sizeof(cp), cp, GL_DYNAMIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,(void*)0);
            glPointSize(8.0f);
            glUniform3f(glGetUniformLocation(colorProg,"color"), 0.6f, 0.6f, 0.6f);
            glDrawArrays(GL_POINTS, 0, 16);

            // выделенная точка — жёлтая
            glPointSize(10.0f);
            glUniform3f(glGetUniformLocation(colorProg,"color"), 1.0f, 1.0f, 0.1f);
            glDrawArrays(GL_POINTS, selectedCP, 1);
        }

        // === draw axes ===
        if(showAxes){
            glUseProgram(colorProg);
            mat4 mvp = proj * view * model;
            glUniformMatrix4fv(glGetUniformLocation(colorProg,"MVP"),1,GL_FALSE,glm::value_ptr(mvp));
            float axisV[] = {
                0,0,0, 1,0,0,
                0,0,0, 0,1,0,
                0,0,0, 0,0,1
            };
            GLuint axVAO, axVBO;
            glGenVertexArrays(1,&axVAO);
            glGenBuffers(1,&axVBO);
            glBindVertexArray(axVAO);
            glBindBuffer(GL_ARRAY_BUFFER,axVBO);
            glBufferData(GL_ARRAY_BUFFER,sizeof(axisV),axisV,GL_STATIC_DRAW);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,(void*)0);

            glLineWidth(2.0f);
            // X (red)
            glUniform3f(glGetUniformLocation(colorProg,"color"), 1,0,0);
            glDrawArrays(GL_LINES, 0, 2);
            // Y (green)
            glUniform3f(glGetUniformLocation(colorProg,"color"), 0,1,0);
            glDrawArrays(GL_LINES, 2, 2);
            // Z (blue)
            glUniform3f(glGetUniformLocation(colorProg,"color"), 0,0,1);
            glDrawArrays(GL_LINES, 4, 2);

            glBindVertexArray(0);
            glDeleteBuffers(1,&axVBO);
            glDeleteVertexArrays(1,&axVAO);
        }

        glfwSwapBuffers(w);
        glfwPollEvents();
    }

    // cleanup color program
    if(colorProg) glDeleteProgram(colorProg);
    glfwTerminate();
    return 0;
}
